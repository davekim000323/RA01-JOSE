"""Drive-to-torque calibration excitation for the G1 on the gantry (routine C.3, v2).

Plays position trajectories chain by chain and logs every lowstate at 500 Hz
with the commanded targets and block markers. The fit runs offline
(``jose-extension/calib/drive_calib_sim.py`` fit family) against MuJoCo inverse
dynamics of the logged motion, minus J^T times the load-cell wrench in the loaded
blocks. The simulation study behind the block list is
``jose-extension/calib/results-v2-loaded-blocks.md``. Its findings shape this
script. Hanging sweeps barely load the wrists, ankles and knees, so the bar and
foot-press blocks are required, and the load cell, not the known mass, is the
absolute anchor.

Blocks, about 55 minutes in total
    sweep    slow sweeps at 0.15 rad/s, one joint at a time through its collision-free
             interval, about 13 minutes for all 29 joints
    mass     sweep again with a known mass strapped at the wrist or ankle (cross-check)
    fourier  5-harmonic motion at 0.1 Hz base frequency, 120 s per chain
    bar      both hands hold a bar fixed to the frame through a load cell, slow offsets
             around the holding pose, 120 s
    press    one foot presses a plate on a scale or force plate, ankle offsets move the
             centre of pressure, 120 s per leg
    chirp    0.03 rad chirp from 0.5 to 6 Hz around the default pose, 20 s per chain
    warm     sweep and mass again after 20 minutes of walking (thermal terms)

Safety. Targets stay 15% inside the URDF limits. If any |tau_est| exceeds 60% of
the effort limit for 50 ms, or any |dq| exceeds 6 rad/s, the target freezes at the
measured position, and after 1 s the robot goes to damping. Each block starts
with a 2 s ramp from the current target.

Sync. At the start of every loaded block the script asks the operator to tap the
load cell twice. The taps show in both logs and align the clocks offline.

Examples
    python -m deploy.calib_excite --backend mujoco --mujoco-xml .../scene_29dof.xml --blocks sweep,fourier,chirp --auto
    python -m deploy.calib_excite --backend unitree --iface enp3s0 --blocks sweep,mass,fourier,bar,press,chirp
"""

from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET

import numpy as np

from .backends import MujocoBackend, UnitreeBackend, key_down
from .g1_spec import SDK_JOINT_NAMES, URDF_PATH, load_spec
from .logger import ChunkLogger

CHAINS = {
    "left_leg": [0, 1, 2, 3, 4, 5], "right_leg": [6, 7, 8, 9, 10, 11], "waist": [12, 13, 14],
    "left_arm": [15, 16, 17, 18, 19, 20, 21], "right_arm": [22, 23, 24, 25, 26, 27, 28],
}
BLOCK_CHAINS = {
    "sweep": ["left_arm", "right_arm", "waist", "left_leg", "right_leg"],
    "mass": ["left_arm", "right_arm", "left_leg", "right_leg"],
    "fourier": ["left_arm", "right_arm", "waist", "left_leg", "right_leg"],
    "bar": ["arms"],
    "press": ["left_leg", "right_leg"],
    "chirp": ["left_arm", "right_arm", "waist", "left_leg", "right_leg"],
    "warm": ["left_arm", "right_arm", "waist", "left_leg", "right_leg"],
}
DURATION = {"sweep": 60.0, "mass": 60.0, "fourier": 120.0, "bar": 120.0, "press": 120.0, "chirp": 20.0, "warm": 60.0}
PROMPT = {
    "mass": "Strap the known mass at the {chain} end (wrist or ankle), then confirm.",
    "bar": "Both hands on the bar, bar clamped to the frame through the load cell. Tap the cell twice, then confirm.",
    "press": "Raise the plate under the {chain} foot until it just touches at the hold pose. Tap the scale twice, then confirm.",
    "warm": "Robot has walked for 20 minutes and is back on the gantry, confirm.",
}
# Holding poses, SDK order offsets from the default pose (rad)
BAR_POSE = {15: 0.2, 22: 0.2, 16: -0.05, 23: 0.05, 18: -0.5, 25: -0.5}  # shoulders forward, elbows open a bit
ARM_ABDUCTION = 0.5
PRESS_EXTEND = {"left_leg": {0: -0.15, 3: 0.25, 4: -0.10}, "right_leg": {6: -0.15, 9: 0.25, 10: -0.10}}


def urdf_limits() -> tuple[np.ndarray, np.ndarray]:
    root = ET.parse(URDF_PATH).getroot()
    lims = {}
    for j in root.findall("joint"):
        lim = j.find("limit")
        if lim is not None and j.get("type") == "revolute":
            lims[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    lo = np.array([lims[n][0] for n in SDK_JOINT_NAMES]); hi = np.array([lims[n][1] for n in SDK_JOINT_NAMES])
    return lo, hi


def fourier_series(rng, T, n_h=5, f0=0.1):
    a, b = rng.normal(0, 1, n_h), rng.normal(0, 1, n_h)
    def f(t):
        s = sum(a[k] * np.sin(2 * np.pi * f0 * (k + 1) * t) + b[k] * (np.cos(2 * np.pi * f0 * (k + 1) * t) - 1) for k in range(n_h))
        return s / (np.abs(a).sum() + 2 * np.abs(b).sum())
    return f


# Hanging from the torso, waist roll and pitch (25 N m) carry the pelvis and both
# legs, about 14 kg. Their own travel is capped, and so is hip pitch and roll travel,
# because swinging a 7 kg leg forward or sideways loads the waist through the same
# lever. Caps are about base +- 0.5 rad, which keeps the waist under the guard.
TRAVEL_CAP = {13: 0.15, 14: 0.2, 0: 0.5, 6: 0.5, 1: 0.4, 7: 0.4}


def _safe_box(col, ids, base, lo2, hi2):
    box = {}
    for i in ids:
        a, b = col.safe_interval(i, base, lo2[i], hi2[i]) if col else (lo2[i], hi2[i])
        if i in TRAVEL_CAP:
            a, b = max(a, base[i] - TRAVEL_CAP[i]), min(b, base[i] + TRAVEL_CAP[i])
        box[i] = (a, b)
    return box


def make_block(name, chain, spec, lo, hi, seed, col=None):
    """Returns (duration, joint ids, target function t -> q_target in SDK order).

    Every block is checked against self-collision on the MJCF. Sweeps move one
    joint at a time inside its collision-free interval at the default pose.
    Multi-joint blocks shrink their amplitude until the whole trajectory is free.
    """
    rng = np.random.default_rng(seed)
    base = spec.default_pos_sdk.copy()
    if chain in ("left_arm", "right_arm"):
        # arms abducted 0.5 rad, at the default pose the bent forearm meets the thigh
        # and torso within a few degrees of shoulder pitch or yaw
        base[16], base[23] = ARM_ABDUCTION, -ARM_ABDUCTION
    lo2, hi2 = lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo)
    T = DURATION[name]
    if name in ("sweep", "mass", "warm"):
        ids = CHAINS[chain]
        speed = 0.15
        box = _safe_box(col, ids, base, lo2, hi2)
        # one cycle per joint, base -> upper -> lower -> base, joints in sequence
        segs, t_acc = [], 0.0
        for i in ids:
            a, b = box[i]
            x0 = float(np.clip(base[i], a, b))
            path = [x0, b, a, x0]
            durs = [abs(path[k + 1] - path[k]) / speed for k in range(3)]
            segs.append((i, t_acc, path, durs))
            t_acc += sum(durs) + 1.0  # 1 s pause between joints
        T = t_acc
        def f(t):
            q = base.copy()
            for i, t0, path, durs in segs:
                tt = t - t0
                if tt <= 0 or tt >= sum(durs):
                    continue
                for k in range(3):
                    if tt <= durs[k]:
                        q[i] = path[k] + (path[k + 1] - path[k]) * (tt / max(durs[k], 1e-9))
                        break
                    tt -= durs[k]
            return q
        return T, ids, f
    if name == "fourier":
        ids = CHAINS[chain]
        box = _safe_box(col, ids, base, lo2, hi2)
        fs = {i: fourier_series(rng, T) for i in ids}
        scale = 1.0
        for _ in range(8):
            def f(t, scale=scale):
                q = base.copy()
                for i in ids:
                    a, b = box[i]
                    q[i] = np.clip(0.5 * (a + b) + scale * 0.45 * (b - a) * fs[i](t), a, b)
                return q
            if col is None or col.trajectory_free(f, T)[0]:
                return T, ids, f
            scale *= 0.8
        raise RuntimeError(f"no collision-free Fourier trajectory for {chain}")
    if name == "chirp":
        ids = CHAINS[chain]
        f0, f1, A = 0.5, 6.0, 0.03
        k = (f1 - f0) / T
        def f(t):
            q = base.copy()
            q[ids] += A * np.sin(2 * np.pi * (f0 * t + 0.5 * k * t * t))
            return np.clip(q, lo2, hi2)
    elif name in ("bar", "press"):
        if name == "bar":
            ids = CHAINS["left_arm"] + CHAINS["right_arm"]
            hold = base.copy()
            hold[16], hold[23] = ARM_ABDUCTION, -ARM_ABDUCTION
            for i, d in BAR_POSE.items():
                hold[i] += d
            amp = {i: 0.15 for i in ids}  # pushes and pulls against the clamped bar
        else:
            ids = CHAINS[chain]
            hold = base.copy()
            for i, d in PRESS_EXTEND[chain].items():
                hold[i] += d
            # knee varies the press force, ankle pitch and roll move the centre of pressure
            amp = {ids[3]: 0.08, ids[4]: 0.10, ids[5]: 0.06}
        if col is not None and not col.free(hold):
            raise RuntimeError(f"{name}:{chain} holding pose self-collides: {col.hits(hold)[:3]}")
        fs = {i: fourier_series(rng, T, n_h=3, f0=0.05) for i in amp}
        for _ in range(8):
            def f(t, amp=dict(amp)):
                q = hold.copy()
                for i, A in amp.items():
                    q[i] += A * fs[i](t)
                return np.clip(q, lo2, hi2)
            if col is None or col.trajectory_free(f, T)[0]:
                return T, ids, f
            amp = {i: 0.8 * A for i, A in amp.items()}
        raise RuntimeError(f"no collision-free {name} trajectory for {chain}")
    else:
        raise ValueError(name)
    if col is not None:
        ok, at = col.trajectory_free(f, T)
        if not ok:
            raise RuntimeError(f"{name}:{chain} self-collides at t={at:.1f} s: {col.hits(f(at))[:3]}")
    return T, ids, f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("mujoco", "unitree"), required=True)
    ap.add_argument("--blocks", default="sweep,mass,fourier,bar,press,chirp")
    ap.add_argument("--chains", default="", help="comma list to restrict chains, e.g. left_arm,left_leg")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--mujoco-xml", required=True, help="Unitree G1 MJCF, used for self-collision checks on every backend")
    ap.add_argument("--auto", action="store_true", help="no operator prompts (MuJoCo dry runs)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="shorten every block, dry runs only")
    ap.add_argument("--torque-guard", type=float, default=0.6)
    ap.add_argument("--log-root", default="logs/g1_calib")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.backend == "unitree" and a.time_scale != 1.0:
        raise SystemExit("--time-scale is for dry runs only")

    from .collision import SelfCollision
    spec = load_spec()
    lo, hi = urdf_limits()
    col = SelfCollision(a.mujoco_xml)
    col.set_baseline(spec.default_pos_sdk)
    # Calibration gains. Hanging from the torso harness, the waist carries the pelvis
    # and both legs, which the policy's waist gains (40) cannot hold, so the waist gets
    # Unitree's stiffer stance gains. Tracking accuracy does not enter the fit, the
    # logged q does.
    kp_cal, kd_cal = spec.kp_sdk.copy(), spec.kd_sdk.copy()
    kp_cal[12:15], kd_cal[12:15] = 200.0, 5.0
    be = (MujocoBackend(spec, a.mujoco_xml, gantry=True, gantry_lift=0.15) if a.backend == "mujoco"
          else UnitreeBackend(spec, a.iface, publish=True))
    log = ChunkLogger(a.log_root, {"tag": "calib", "blocks": a.blocks, "argv": a.__dict__, "spec": spec.describe(),
                                   "torque_guard": a.torque_guard, "time_unix": time.time()})
    be.on_lowstate = log.low
    dt = 0.01
    events = []
    only = set(filter(None, a.chains.split(",")))
    q_cmd = be.read().q.copy()

    def run_target(fun, T, block_id, label):
        nonlocal q_cmd
        start = q_cmd.copy()
        t0 = be.now()
        over = 0
        frozen_at = None
        while True:
            st = be.read()
            t = be.now() - t0
            if t >= T + 2.0:
                return True
            if t < 2.0:  # ramp from the current target
                s = 0.5 - 0.5 * np.cos(np.pi * t / 2.0)
                tgt = (1 - s) * start + s * fun(0.0)
            else:
                tgt = fun((t - 2.0) / a.time_scale) if a.time_scale != 1.0 else fun(t - 2.0)
            bad = np.any(np.abs(st.tau_est) > a.torque_guard * spec.effort_sdk) or np.any(np.abs(st.dq) > 6.0)
            over = over + 1 if bad else 0
            if over * dt >= 0.05 and frozen_at is None:
                frozen_at = t
                q_cmd = st.q.copy()
                events.append({"t": be.now(), "block": label, "kind": "guard",
                               "msg": f"max |tau|/limit {np.max(np.abs(st.tau_est) / spec.effort_sdk):.2f}, max |dq| {np.max(np.abs(st.dq)):.1f}"})
            if frozen_at is not None:
                be.command(q_cmd, kp_cal, kd_cal)
                if t - frozen_at > 1.0:
                    be.command(st.q, np.zeros(29), np.full(29, 3.0))
                    return False
            else:
                q_cmd = tgt
                be.command(tgt, kp_cal, kd_cal)
            log.ctl({"t": be.now(), "block": block_id, "q_target": q_cmd, "guard": frozen_at is not None})
            be.advance(dt)

    def confirm(msg):
        if a.auto:
            return
        print("\n>>> " + msg)
        if a.backend == "unitree":
            print("    press A on the remote, or Enter here")
        input("    ")

    block_id = 0
    ok = True
    try:
        confirm("Robot hanging on the gantry, feet clear of the ground, e-stop in hand. Confirm to ramp to the default pose.")
        ok = run_target(lambda t: spec.default_pos_sdk, 1.0, block_id, "home")
        for name in a.blocks.split(","):
            for chain in BLOCK_CHAINS[name]:
                if only and chain not in only and not (chain == "arms" and only & {"left_arm", "right_arm"}):
                    continue
                if not ok:
                    break
                block_id += 1
                label = f"{name}:{chain}"
                if name in PROMPT:
                    confirm(PROMPT[name].format(chain=chain.replace("_", " ")))
                T, ids, fun = make_block(name, chain, spec, lo, hi, a.seed * 100 + block_id, col)
                Ts = T * a.time_scale
                ramp = lambda u, q0=q_cmd.copy(), q1=fun(0.0): (1 - u) * q0 + u * q1
                if not col.trajectory_free(ramp, 1.0, dt=0.05)[0]:
                    print(f"[calib] direct ramp into {label} self-collides, going through the default pose")
                    ok = run_target(lambda t: spec.default_pos_sdk, 1.0, block_id, "home")
                    if not ok:
                        break
                events.append({"t": be.now(), "block": label, "kind": "start", "id": block_id, "duration_s": Ts})
                print(f"[calib] block {block_id} {label}, {Ts:.0f} s")
                ok = run_target(fun, Ts, block_id, label)
                events.append({"t": be.now(), "block": label, "kind": "end" if ok else "aborted", "id": block_id})
        if ok:
            run_target(lambda t: spec.default_pos_sdk, 1.0, block_id + 1, "home")
    except KeyboardInterrupt:
        events.append({"t": be.now(), "kind": "interrupted"})
    finally:
        st = be.read()
        be.command(st.q, np.zeros(29), np.full(29, 3.0))
        if a.backend == "unitree":
            time.sleep(0.5)
        be.close()
        out = log.close(events)
        print(f"[calib] {log.counts['low']} lowstate records, {len(events)} events, log {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
