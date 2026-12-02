"""Run a frozen JOSE teacher on the G1 (or in MuJoCo) with JOSE beside the IMU.

Modes
    passive   Never sends a command. Reads rt/lowstate, runs JOSE and the teacher
              (its action is logged, not sent) and logs everything. Use it on the
              gantry, under Unitree's own controller, and for calibration logging.
    policy    Releases the built-in controller and drives the robot with the
              teacher. Base state sources are switchable live (IMU or JOSE), with
              a watchdog that reverts to the IMU and a latched damping stop.

Remote (policy mode)
    start        damping -> 3 s ramp to the default pose, then stand
    R1           stand -> policy
    L1 + A       angular velocity and gravity from JOSE
    L1 + X       angular velocity and gravity from the IMU
    L1 + Y       linear velocity source, cycle jose -> zero -> jose
    L2 + B       damping stop (latched, restart the script to clear)
    left stick   vx (up, 0 to 1 m/s) and vy, right stick x is the yaw rate

Examples
    # MuJoCo dry run, zero-action teacher, gantry on, 20 s
    python -m deploy.run_g1 --backend mujoco --mujoco-xml <unitree_mujoco>/unitree_robots/g1/scene_29dof.xml \\
        --jose dry_run_jose.pt --gantry --duration 20 --script dry
    # G1 shadow logging, nothing is sent
    python -m deploy.run_g1 --backend unitree --iface enp3s0 --mode passive --jose jose.pt --teacher policy.pt
    # G1 closed loop on the gantry, IMU sources, JOSE linear velocity
    python -m deploy.run_g1 --backend unitree --iface enp3s0 --mode policy --jose jose.pt --teacher policy.pt
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .backends import MujocoBackend, UnitreeBackend, key_down
from .control import ObsBuilder, Sources, Watchdog, WatchdogCfg, projected_gravity_from_quat, tilt_deg, angle_between_deg
from .g1_spec import CMD_RANGES, load_spec
from .logger import ChunkLogger
from .models import JoseEstimator, RandomTeacher, TeacherPolicy

SRC_CODE = {"imu": 0, "jose": 1, "truth": 2, "zero": 3}
MODE_CODE = {"damp": 0, "ramp": 1, "stand": 2, "policy": 3, "passive": 4}


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    except Exception:
        return "unknown"


def load_tau_calib(path: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Per-joint affine map tau = a * tau_est + c in SDK order, identity when absent."""
    if not path:
        return np.ones(29), np.zeros(29)
    d = json.loads(Path(path).read_text())
    return np.asarray(d["a"], float), np.asarray(d["c"], float)


def dry_script(t: float) -> dict:
    """Scripted operator for the MuJoCo dry run, mirrors the remote sequence."""
    ev = {}
    if t >= 0.5:
        ev["start"] = True
    if t >= 4.0:
        ev["R1"] = True
    if 6.0 <= t < 12.0:
        ev["cmd"] = (0.5, 0.0, 0.0)
    if 8.0 <= t < 8.03:
        ev["jose"] = True
    return ev


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("mujoco", "unitree"), required=True)
    ap.add_argument("--mode", choices=("passive", "policy"), default="policy")
    ap.add_argument("--teacher", help="TorchScript policy.pt or rsl-rl model_*.pt, omit for a zero-action stub")
    ap.add_argument("--jose", required=True, help="JOSE estimator checkpoint")
    ap.add_argument("--deploy-cfg", help="tools/export_deploy_cfg.py output, recommended")
    ap.add_argument("--tau-calib", help="per-joint torque calibration JSON (a, c)")
    ap.add_argument("--lin-source", choices=("jose", "zero", "truth"), default="jose")
    ap.add_argument("--start-sources", choices=("imu", "jose", "truth"), default="imu",
                    help="source of angular velocity and gravity at policy start")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--mujoco-xml")
    ap.add_argument("--gantry", action="store_true", help="MuJoCo only, hold the pelvis")
    ap.add_argument("--push", type=float, nargs=2, metavar=("T", "IMPULSE"), help="MuJoCo lateral push")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds, 0 runs until Ctrl-C")
    ap.add_argument("--script", choices=("none", "dry"), default="none", help="MuJoCo scripted operator")
    ap.add_argument("--log-root", default="logs/g1_deploy")
    ap.add_argument("--tag", default="")
    ap.add_argument("--gate-deg", type=float, default=15.0)
    ap.add_argument("--damp-kd", type=float, default=3.0)
    a = ap.parse_args(argv)

    spec = load_spec(a.deploy_cfg)
    jose = JoseEstimator(a.jose)
    teacher = TeacherPolicy(a.teacher) if a.teacher else RandomTeacher()
    if getattr(teacher, "in_dim", None) not in (None, 495):
        raise SystemExit(f"teacher input width {teacher.in_dim}, expected 495")
    tau_a, tau_c = load_tau_calib(a.tau_calib)

    if a.backend == "mujoco":
        if not a.mujoco_xml:
            raise SystemExit("--mujoco-xml is required for the MuJoCo backend")
        be = MujocoBackend(spec, a.mujoco_xml, gantry=a.gantry, push=tuple(a.push) if a.push else None)
    else:
        if a.lin_source == "truth" or a.start_sources == "truth":
            raise SystemExit("truth sources exist only in MuJoCo")
        be = UnitreeBackend(spec, a.iface, publish=(a.mode == "policy"))

    meta = {
        "tag": a.tag or f"{a.backend}_{a.mode}", "argv": sys.argv, "git": git_rev(), "host": platform.node(),
        "spec_source": spec.source, "spec": spec.describe(), "jose": jose.meta, "jose_path": a.jose,
        "teacher": a.teacher, "teacher_kind": teacher.kind, "tau_calib": a.tau_calib,
        "time_unix": time.time(),
    }
    log = ChunkLogger(a.log_root, meta)
    be.on_lowstate = log.low
    obs_b = ObsBuilder(spec)
    wd = Watchdog(WatchdogCfg(jose_gate_deg=a.gate_deg))
    sources = Sources(lin=a.lin_source, ang="imu", grav="imu")
    mode = "passive" if a.mode == "passive" else "damp"
    damp_kd = np.full(29, a.damp_kd)
    last_action = np.zeros(29)
    cmd = np.zeros(3)
    ramp_t0, ramp_q0 = None, None
    latched = False
    prev_keys = 0
    t_start = be.now()
    st = be.read()
    print(f"[run_g1] {be.name} {a.mode}, log {log.dir}, teacher {teacher.kind}, JOSE window {jose.window}")

    try:
        while True:
            tic = time.perf_counter()
            st = be.read()
            t = be.now() - t_start
            if a.duration and t >= a.duration:
                break
            age = (time.perf_counter() - st.t) if a.backend == "unitree" else 0.0
            g_imu = projected_gravity_from_quat(st.quat)
            tau = tau_a * st.tau_est + tau_c
            tau_norm = np.clip(tau, -spec.effort_sdk, spec.effort_sdk) / spec.effort_sdk
            j = jose.step(st.q, st.dq, st.gyro, g_imu, tau_norm, last_action)

            # ---- operator input
            ev = dry_script(t) if (a.backend == "mujoco" and a.script == "dry") else {}
            keys = st.keys
            pressed = lambda k: key_down(keys, k) and not key_down(prev_keys, k)
            if a.backend == "unitree":
                lx, ly, rx, _ = st.stick
                cmd = np.array([np.clip(ly, 0, 1) * CMD_RANGES["vx"][1], -lx * CMD_RANGES["vy"][1], -rx * CMD_RANGES["wz"][1]])
                cmd[np.abs(cmd) < 0.05] = 0.0
            else:
                cmd = np.array(ev.get("cmd", (0.0, 0.0, 0.0)))
            if key_down(keys, "L2") and key_down(keys, "B"):
                mode, latched = "damp", True
                wd.events.append({"t": t, "kind": "damp", "msg": "operator stop"})

            # ---- mode machine
            if mode == "damp" and not latched and (pressed("start") or ev.get("start")) and a.mode == "policy":
                mode, ramp_t0, ramp_q0 = "ramp", t, st.q.copy()
            if mode == "stand" and (pressed("R1") or ev.get("R1")):
                mode = "policy"
                obs_b.reset()
                src = a.start_sources
                sources.ang = sources.grav = src
                wd.events.append({"t": t, "kind": "mode", "msg": f"policy, sources {sources.as_dict()}"})
            if mode == "policy":
                if (key_down(keys, "L1") and pressed("A")) or (ev.get("jose") and sources.ang != "jose"):
                    sources.ang = sources.grav = "jose"
                    wd.events.append({"t": t, "kind": "switch", "msg": "ang, grav -> jose"})
                if key_down(keys, "L1") and pressed("X"):
                    sources.ang = sources.grav = "imu"
                    wd.events.append({"t": t, "kind": "switch", "msg": "ang, grav -> imu"})
                if key_down(keys, "L1") and pressed("Y"):
                    sources.lin = "zero" if sources.lin == "jose" else "jose"
                    wd.events.append({"t": t, "kind": "switch", "msg": f"lin -> {sources.lin}"})
            prev_keys = keys

            # ---- observation, from the selected sources
            tr = st.truth or {}
            pick = {
                "lin": {"jose": j[0:3], "zero": np.zeros(3), "truth": tr.get("lin_vel_b", np.zeros(3)), "imu": np.zeros(3)},
                "ang": {"jose": j[3:6], "imu": st.gyro, "truth": tr.get("ang_vel_b", st.gyro)},
                "grav": {"jose": j[6:9], "imu": g_imu, "truth": g_imu},
            }
            lin, ang, grav = pick["lin"][sources.lin], pick["ang"][sources.ang], pick["grav"][sources.grav]
            frame = {
                "base_lin_vel": lin, "base_ang_vel": ang, "projected_gravity": grav, "velocity_commands": cmd,
                "joint_pos_rel": spec.to_policy(st.q - spec.default_pos_sdk), "joint_vel_rel": spec.to_policy(st.dq),
                "last_action": last_action,
            }
            obs = obs_b.push(frame)
            action = teacher(obs)

            # ---- watchdog, then the command
            verdict = "ok"
            if mode in ("policy", "stand", "ramp"):
                verdict = wd.check(t, age, g_imu, st.dq, j if mode == "policy" else None, jose.warm, sources)
                if verdict == "damp":
                    mode, latched = "damp", True
                elif verdict == "revert" and mode == "policy":
                    sources.ang = sources.grav = "imu"
                elif verdict == "revert_lin" and mode == "policy":
                    sources.lin = "zero"
            if mode == "damp":
                be.command(st.q, np.zeros(29), damp_kd)
            elif mode == "ramp":
                s = min(1.0, (t - ramp_t0) / 3.0)
                be.command((1 - s) * ramp_q0 + s * spec.default_pos_sdk, s * spec.kp_sdk, spec.kd_sdk)
                if s >= 1.0:
                    mode = "stand"
            elif mode == "stand":
                be.command(spec.default_pos_sdk, spec.kp_sdk, spec.kd_sdk)
            elif mode == "policy":
                q_t = spec.default_pos_sdk + spec.to_sdk(action) * spec.action_scale
                be.command(q_t, spec.kp_sdk, spec.kd_sdk)
            if mode == "policy" or mode == "passive":
                last_action = action  # in passive mode, what the teacher would have sent

            rec = {
                "t": t, "mode": MODE_CODE[mode], "src_lin": SRC_CODE[sources.lin], "src_ang": SRC_CODE[sources.ang],
                "src_grav": SRC_CODE[sources.grav], "cmd": cmd, "action": action, "jose": j, "jose_warm": jose.warm,
                "imu_gyro": st.gyro, "imu_grav": g_imu, "tilt_imu": tilt_deg(g_imu),
                "jose_tilt_err": angle_between_deg(j[6:9], g_imu), "compute_ms": 1e3 * (time.perf_counter() - tic),
                "verdict": {"ok": 0, "revert": 1, "revert_lin": 3, "damp": 2}[verdict],
            }
            for k, v in tr.items():
                rec[f"truth_{k}"] = v
            log.ctl(rec)
            be.advance(spec.policy_dt)
    except KeyboardInterrupt:
        print("[run_g1] interrupted, damping")
    finally:
        try:
            be.command(st.q, np.zeros(29), damp_kd)
            if a.backend == "unitree" and a.mode == "policy":
                time.sleep(0.5)
        finally:
            be.close()
            out = log.close(wd.events)
            print(f"[run_g1] {log.counts['low']} lowstate and {log.counts['ctl']} control records in {out}")
            for e in wd.events[:20]:
                print("  event", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
