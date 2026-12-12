"""Teacher-only probe: how much does the teacher care about errors in each state channel?

No estimator is involved. The teacher is fed its own true state with one
controlled error on one channel (base linear velocity, gyro, or gravity):
a constant bias, white noise, or a delay of k steps. The robots are split into
groups, one condition per group, so every condition runs side by side in one
simulation. The output is the fall rate per condition at one slope.

    python tools/probe_teacher.py --headless --slope 0.4 --output probe_s0.4.json

``--dump N`` instead records about N teacher-rollout steps (true state,
encoders, IMU, solver torque, last action, teacher action) to an .npz, for
fitting estimators/students offline.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--slope", type=float, default=None, help="Fixed slope (rise/run); default: the task's own terrain")
parser.add_argument("--task", default="Isaac-G1-PPO-Walk-SteepSlope-Estimator-JOSE-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--teacher-checkpoint", dest="teacher_checkpoint", required=True)
parser.add_argument("--per-condition", dest="per_condition", type=int, default=96)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--commands", choices=("straight", "random"), default="straight")
parser.add_argument("--seed", type=int, default=20042)
parser.add_argument("--output", required=True)
parser.add_argument("--dump", type=int, default=0, help="Record this many rollout steps instead of probing")
parser.add_argument("--dump-envs", dest="dump_envs", type=int, default=256)
parser.add_argument("--adapter", default="ppo_walk")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import jose  # noqa: E402,F401
from jose.estimator.adapters import make_policy_adapter  # noqa: E402
from jose.estimator.torque import torque_noise_preset  # noqa: E402
from jose.skrl_compat import force_skrl_isaaclab_reset  # noqa: E402
from jose.teacher_setup import build_env_and_teacher  # noqa: E402

CHANNELS = {"lin_vel": slice(0, 3), "gyro": slice(3, 6), "gravity": slice(6, 9)}
# sizes: m/s for lin_vel, rad/s for gyro, degrees of tilt for gravity; delays in steps (20 ms)
SIZES = {
    "lin_vel": {"bias": [0.05, 0.1, 0.2, 0.4], "noise": [0.05, 0.1, 0.2, 0.4]},
    "gyro": {"bias": [0.05, 0.1, 0.2, 0.4], "noise": [0.1, 0.2, 0.4, 0.8]},
    "gravity": {"bias": [1.0, 2.0, 4.0, 8.0], "noise": [1.0, 2.0, 4.0, 8.0]},
}
DELAYS = [1, 2, 4]


def conditions():
    out = [("clean", "none", 0.0)]
    for ch in CHANNELS:
        for kind in ("bias", "noise"):
            out += [(ch, kind, s) for s in SIZES[ch][kind]]
        out += [(ch, "delay", float(k)) for k in DELAYS]
    return out


def straight_commands(env_cfg, episode_s):
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (0.3, 1.0)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.0
    if hasattr(cmd, "rel_heading_envs"):
        cmd.rel_heading_envs = 0.0
    cmd.resampling_time_range = (episode_s + 100.0, episode_s + 100.0)


def tilt(g: torch.Tensor, axis: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
    """Rotate unit-ish vectors g about unit axes by deg (Rodrigues)."""
    a = torch.deg2rad(deg)[:, None]
    c, s = torch.cos(a), torch.sin(a)
    return g * c + torch.cross(axis, g, dim=-1) * s + axis * (axis * g).sum(-1, keepdim=True) * (1 - c)


def random_unit(n, dev, gen, horizontal=False):
    v = torch.randn(n, 3, device=dev, generator=gen)
    if horizontal:
        v[:, 2] = 0.0
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    conds = conditions()
    n = args_cli.dump_envs if args_cli.dump else args_cli.per_condition * len(conds)
    env_cfg.scene.num_envs = n
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    if args_cli.slope is not None:
        from jose.ppo_walk.terrain_env_cfg import fixed_slope_terrain_cfg

        env_cfg.scene.terrain.terrain_generator = fixed_slope_terrain_cfg(args_cli.slope)
        env_cfg.scene.terrain.max_init_terrain_level = None
        if getattr(env_cfg, "curriculum", None) is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
            env_cfg.curriculum.terrain_levels = None
    if args_cli.commands == "straight":
        straight_commands(env_cfg, env_cfg.episode_length_s)
    env, teacher = build_env_and_teacher(
        args_cli.task, args_cli.adapter, env_cfg, agent_cfg, str(Path(args_cli.teacher_checkpoint).resolve()),
        args_cli.device, seed=args_cli.seed,
    )
    if args_cli.dump:
        adapter = make_policy_adapter(args_cli.adapter, env, "all", use_imu=True, use_torque=True,
                                      torque_source="solver", torque_noise=torque_noise_preset("none"),
                                      use_action=True)
    else:
        adapter = make_policy_adapter(args_cli.adapter, env, "all")
    teacher.enable_training_mode(False, apply_to_models=True)
    force_skrl_isaaclab_reset(env)
    obs, _ = env.reset()
    dev = obs.device
    gen = torch.Generator(device=dev).manual_seed(args_cli.seed)

    if args_cli.dump:
        dump(env, adapter, teacher, obs, dev)
        env.close()
        return

    cid = torch.arange(n, device=dev) % len(conds)
    ch_of = [c[0] for c in conds]
    kind_of = [c[1] for c in conds]
    size = torch.tensor([c[2] for c in conds], device=dev)[cid]
    sel = {(ch, kind): torch.tensor([ch_of[i] == ch and kind_of[i] == kind for i in range(len(conds))],
                                    device=dev)[cid] for ch in CHANNELS for kind in ("bias", "noise", "delay")}
    bias_dir = {ch: random_unit(n, dev, gen, horizontal=False) for ch in CHANNELS}
    tilt_axis = random_unit(n, dev, gen, horizontal=True)
    max_delay = max(DELAYS)
    ring = None
    active = torch.ones(n, dtype=torch.bool, device=dev)
    died = torch.zeros(n, dtype=torch.bool, device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    with torch.inference_mode():
        for t in range(args_cli.steps):
            true = adapter.estimator_target()
            if ring is None:
                ring = true[None].repeat(max_delay + 1, 1, 1)
            ring = torch.roll(ring, 1, dims=0)
            ring[0] = true
            est = true.clone()
            for ch, sl in CHANNELS.items():
                if ch == "gravity":
                    g = true[:, sl]
                    m = sel[(ch, "bias")]
                    if bool(m.any()):
                        est[m, sl] = tilt(g[m], tilt_axis[m], size[m])
                    m = sel[(ch, "noise")]
                    if bool(m.any()):
                        ax = random_unit(int(m.sum()), dev, gen, horizontal=True)
                        ang = size[m] * torch.randn(int(m.sum()), device=dev, generator=gen).abs()
                        est[m, sl] = tilt(g[m], ax, ang)
                else:
                    m = sel[(ch, "bias")]
                    if bool(m.any()):
                        est[m, sl] = true[m, sl] + size[m, None] * bias_dir[ch][m]
                    m = sel[(ch, "noise")]
                    if bool(m.any()):
                        est[m, sl] = true[m, sl] + size[m, None] * torch.randn(int(m.sum()), 3, device=dev,
                                                                               generator=gen)
                m = sel[(ch, "delay")]
                if bool(m.any()):
                    k = size[m].long()
                    est[m, sl] = ring[k, torch.nonzero(m).flatten(), sl]
            action = adapter.action(teacher, adapter.inject_estimate(obs, est))
            obs, _, term, trunc, _ = env.step(action)
            length += active.long()
            term = term.flatten().bool()
            trunc = trunc.flatten().bool()
            died |= active & term
            active &= ~(term | trunc)
            if not bool(active.any()):
                break

    rows = []
    for i, (ch, kind, s) in enumerate(conds):
        m = cid == i
        rows.append({"channel": ch, "kind": kind, "size": s, "robots": int(m.sum()),
                     "deaths": int(died[m].sum()), "death_rate": 100.0 * float(died[m].float().mean()),
                     "episode_length_mean": float(length[m].float().mean())})
    report = {"slope_ratio": args_cli.slope,
              "slope_deg": None if args_cli.slope is None else math.degrees(math.atan(args_cli.slope)),
              "task": args_cli.task, "commands": args_cli.commands, "teacher_checkpoint": args_cli.teacher_checkpoint,
              "steps": args_cli.steps, "units": {"lin_vel": "m/s", "gyro": "rad/s", "gravity": "deg tilt",
                                                 "delay": "steps of 20 ms"},
              "conditions": rows}
    Path(args_cli.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args_cli.output).write_text(json.dumps(report, indent=2))
    for r in rows:
        print(f"{r['channel']:8s} {r['kind']:5s} {r['size']:6.2f}  deaths {r['deaths']:3d}/{r['robots']}"
              f"  ({r['death_rate']:5.1f}%)")
    env.close()


def dump(env, adapter, teacher, obs, dev):
    """Teacher rollout (true state in the loop) for offline probe/estimator fits."""
    from jose.schema import PPO_WALK_HISTORY_LENGTH, PPO_WALK_TERM_LAYOUT

    obs_l, frames, targets, actions, dones = [], [], [], [], []
    steps = math.ceil(args_cli.dump / args_cli.dump_envs)
    with torch.inference_mode():
        for _ in range(steps):
            frame = adapter.estimator_input()
            target = adapter.estimator_target()
            action = adapter.action(teacher, obs)
            obs_l.append(obs.half().cpu())
            frames.append(frame.half().cpu())
            targets.append(target.float().cpu())
            actions.append(action.half().cpu())
            obs, _, term, trunc, _ = env.step(action)
            dones.append((term | trunc).flatten().cpu())
    done = torch.stack(dones, 1).numpy()  # (E, T): episode ended after this step
    # episode id per (env, step): unique across envs, increments after each done
    ep = np.cumsum(np.concatenate([np.zeros((done.shape[0], 1), bool), done[:, :-1]], 1), 1)
    ep = ep + (np.arange(done.shape[0])[:, None] * 10000)
    layout = {
        "policy_dim": int(obs_l[0].shape[-1]), "history_length": PPO_WALK_HISTORY_LENGTH,
        "terms": [{"name": n, "dim_per_frame": d, "start": st, "obs_scale": sc} for n, d, st, sc in PPO_WALK_TERM_LAYOUT],
        "privileged": {},
        "note": "Each term block holds history_length frames, oldest first; block = [start, start + dim*history_length). "
                "Values are stored after the obs_scale (base_ang_vel is x0.2).",
    }
    for n, d, st, sc in PPO_WALK_TERM_LAYOUT:
        if n in ("base_lin_vel", "base_ang_vel", "projected_gravity"):
            layout["privileged"][n] = {"block": [st, st + d * PPO_WALK_HISTORY_LENGTH],
                                       "newest_frame": [st + d * (PPO_WALK_HISTORY_LENGTH - 1),
                                                        st + d * PPO_WALK_HISTORY_LENGTH], "obs_scale": sc}
    Path(args_cli.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args_cli.output).with_suffix(".layout.json").write_text(json.dumps(layout, indent=2))
    np.savez_compressed(
        args_cli.output,
        policy_obs=torch.stack(obs_l, 1).numpy(), frames=torch.stack(frames, 1).numpy(),
        targets=torch.stack(targets, 1).numpy(), teacher_actions=torch.stack(actions, 1).numpy(),
        dones=done, episode_id=ep.astype(np.int64),
        target_names=np.array(adapter.schema.estimator_target_names),
        frame_layout=np.array(["joint_pos(29)", "joint_vel(29)", "gyro(3)", "projected_gravity(3)",
                               "solver_torque/limit(29)", "last_action(29)"]),
        dt=float(env.unwrapped.step_dt), slope=-1.0 if args_cli.slope is None else args_cli.slope,
    )
    print("dumped", len(frames) * args_cli.dump_envs, "steps to", args_cli.output)


if __name__ == "__main__":
    main()
    simulation_app.close()
