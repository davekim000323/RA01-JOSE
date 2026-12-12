"""Straight-walking check on terrain of one fixed slope.

Commands are straight only: forward speed drawn from ``--vx-range`` once per
episode, no lateral or yaw command, no resampling, no standing robots. Each of
the ``--num-envs`` robots runs exactly one episode (up to ``--steps`` policy
steps), so the death rate is over ``num_envs`` episodes.

Reported per slope:

* deaths (terminated before the time limit), first episode per robot;
* commanded vs actual forward speed by facing. Facing is the heading against
  the true downhill direction of the ground under the robot, from a plane fit to
  the four height-scanner hits (uphill: cos > 0.34, downhill: cos < -0.34,
  across otherwise). Steps on flat ground (pyramid tops, valleys) are left out.
  Actual speed is the body-frame forward velocity, the quantity the tracking
  reward uses;
* with ``--estimator-checkpoint``: the same through the estimate, plus the
  gravity tilt error and the lag of the estimated gravity behind the true one
  (cross-correlation over the last ``--lag-window`` steps of each episode),
  for deaths and survivors separately.

The original JOSE ground-truth warm-up applies when ``JOSE_GT_WARMUP`` is set
(teacher on the true state for the first W steps of each episode).

With ``--video DIR`` it records the first ``--steps`` steps of camera following
robot 0 instead (needs ``--enable_cameras``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="JOSE straight-walking slope check")
parser.add_argument("--slope", type=float, required=True, help="Slope ratio (rise over run)")
parser.add_argument("--task", default="Isaac-G1-PPO-Walk-SteepSlope-Estimator-JOSE-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--teacher-checkpoint", dest="teacher_checkpoint", required=True)
parser.add_argument("--estimator-checkpoint", dest="estimator_checkpoint", default=None)
parser.add_argument("--num-envs", dest="num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--vx-range", dest="vx_range", type=float, nargs=2, default=(0.3, 1.0))
parser.add_argument("--vy-range", dest="vy_range", type=float, nargs=2, default=(0.0, 0.0))
parser.add_argument("--wz-range", dest="wz_range", type=float, nargs=2, default=(0.0, 0.0))
parser.add_argument("--resample-s", dest="resample_s", type=float, default=None,
                    help="Resample commands every this many seconds (default: one command per episode)")
parser.add_argument("--seed", type=int, default=20042)
parser.add_argument("--lag-window", dest="lag_window", type=int, default=100)
parser.add_argument("--max-lag", dest="max_lag", type=int, default=15)
parser.add_argument("--video", default=None, help="Directory for a demo clip instead of the evaluation")
parser.add_argument("--output", default=None)
parser.add_argument("--traj", default=None, help="Save body positions of the first --traj-envs robots and the nearby terrain mesh to this .npz")
parser.add_argument("--traj-envs", dest="traj_envs", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401

from jose.estimator.adapters import make_policy_adapter  # noqa: E402
from jose.estimator.pipeline import (  # noqa: E402
    HistoryBuffer, adapter_input_options, gravity_tilt_error_deg, gt_warmup_steps, load_estimator, warmup_action,
)
from jose.ppo_walk.terrain_env_cfg import fixed_slope_terrain_cfg  # noqa: E402
from jose.skrl_compat import force_skrl_isaaclab_reset  # noqa: E402
from jose.teacher_setup import build_env_and_teacher  # noqa: E402

FACINGS = ("uphill", "downhill", "across")


def straight_commands(env_cfg, vx_range, episode_s, vy_range=(0.0, 0.0), wz_range=(0.0, 0.0), resample_s=None):
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = tuple(vx_range)
    cmd.ranges.lin_vel_y = tuple(vy_range)
    cmd.ranges.ang_vel_z = tuple(wz_range)
    if getattr(cmd.ranges, "heading", None) is not None:
        cmd.ranges.heading = (0.0, 0.0)
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.0
    if hasattr(cmd, "rel_heading_envs"):
        cmd.rel_heading_envs = 0.0
    r = resample_s if resample_s else episode_s + 100.0
    cmd.resampling_time_range = (r, r)


def ground_gradient(scanner) -> torch.Tensor:
    """World-frame (dz/dx, dz/dy) from a least-squares plane through the ray hits."""
    hits = scanner.data.ray_hits_w  # (N, R, 3)
    xy = hits[..., :2] - hits[..., :2].mean(dim=1, keepdim=True)
    z = hits[..., 2] - hits[..., 2].mean(dim=1, keepdim=True)
    a = xy.transpose(1, 2) @ xy  # (N, 2, 2)
    b = xy.transpose(1, 2) @ z.unsqueeze(-1)  # (N, 2, 1)
    a = a + 1e-6 * torch.eye(2, device=a.device)
    grad = torch.linalg.solve(a, b).squeeze(-1)
    return torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)


def best_lag(est: np.ndarray, true: np.ndarray, max_lag: int) -> int:
    """Lag k (steps) maximising corr(est[t], true[t-k]); est, true are (T, C)."""
    best, best_k = -np.inf, 0
    for k in range(0, max_lag + 1):
        e = est[k:] if k else est
        t = true[: len(true) - k] if k else true
        e = e - e.mean(axis=0)
        t = t - t.mean(axis=0)
        den = np.sqrt((e * e).sum() * (t * t).sum())
        if den <= 1e-12:
            continue
        c = (e * t).sum() / den
        if c > best:
            best, best_k = c, k
    return best_k


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.scene.terrain.terrain_generator = fixed_slope_terrain_cfg(args_cli.slope)
    env_cfg.scene.terrain.max_init_terrain_level = None
    if getattr(env_cfg, "curriculum", None) is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
        env_cfg.curriculum.terrain_levels = None
    straight_commands(env_cfg, args_cli.vx_range, env_cfg.episode_length_s, args_cli.vy_range, args_cli.wz_range,
                      args_cli.resample_s)

    wrap_raw, render_mode = None, None
    if args_cli.video:
        import gymnasium as gym

        render_mode = "rgb_array"
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = (2.5, 2.5, 1.3)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.3)
        Path(args_cli.video).mkdir(parents=True, exist_ok=True)
        deg = round(math.degrees(math.atan(args_cli.slope)))

        def wrap_raw(raw):
            return gym.wrappers.RecordVideo(
                raw, video_folder=args_cli.video, name_prefix=f"slope{deg}deg",
                step_trigger=lambda step: step == 0, video_length=args_cli.steps, disable_logger=True,
            )

    env, teacher_agent = build_env_and_teacher(
        args_cli.task, "ppo_walk", env_cfg, agent_cfg,
        str(Path(args_cli.teacher_checkpoint).resolve()), args_cli.device,
        seed=args_cli.seed, render_mode=render_mode, wrap_raw=wrap_raw,
    )
    estimator = None
    if args_cli.estimator_checkpoint:
        estimator, payload = load_estimator(args_cli.estimator_checkpoint, args_cli.device)
        adapter = make_policy_adapter("ppo_walk", env, payload["joint_preset"], **adapter_input_options(payload))
        est_type = payload["model_config"]["type"]
        window = payload["window"]
        estimator.eval()
        if payload["model_config"].get("output_dim") != adapter.schema.estimator_target_dim:
            # Distillation student: the network outputs the action (estimator/student.py).
            from jose.estimator.student import make_student

            adapter = make_student(adapter)
    else:
        adapter = make_policy_adapter("ppo_walk", env, "all")
        est_type, window = "LSTM", 1
    core = adapter.core_env
    robot = core.scene["robot"]
    scanner = core.scene["height_scanner"]
    teacher_agent.enable_training_mode(False, apply_to_models=True)
    warmup = gt_warmup_steps() if estimator is not None else 0
    student = bool(getattr(adapter, "is_student", False))
    names = tuple(adapter.schema.estimator_target_names)
    grav_ids = [names.index(f"projected_gravity_{a}") for a in "xyz"] if not student else []

    force_skrl_isaaclab_reset(env)
    obs, _ = env.reset()
    n = obs.shape[0]
    dev = obs.device
    history = HistoryBuffer(n, window, adapter.input_dim, dev) if estimator is not None else None
    active = torch.ones(n, dtype=torch.bool, device=dev)
    died = torch.zeros(n, dtype=torch.bool, device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    cmd_vx = core.command_manager.get_command("base_velocity")[:, 0].clone()
    slope_ok = 0.5 * args_cli.slope
    sums = {f: torch.zeros(3, device=dev, dtype=torch.float64) for f in FACINGS}  # cmd, actual, count
    tilt_all = [0.0, 0]
    track = torch.zeros(4, device=dev, dtype=torch.float64)  # |v_xy error|, |wz error|, |v_xy cmd|, steps
    lw = args_cli.lag_window
    ring_est = torch.zeros(n, lw, 3, device=dev)
    ring_true = torch.zeros(n, lw, 3, device=dev)
    ring_tilt = torch.zeros(n, lw, device=dev)
    ends = []  # (died, length, lag, tilt_last1s)
    traj = [] if args_cli.traj else None

    with torch.inference_mode():
        for t in range(args_cli.steps):
            if estimator is not None:
                frame = adapter.estimator_input()
                target = adapter.estimator_target()
                seq = history.push(frame)
                estimate = estimator.predict(frame if est_type.upper() == "MLP" else seq)
                live = length >= warmup
                if not student:
                    tilt = gravity_tilt_error_deg(estimate, target, adapter.schema)
                    use = active & live
                    tilt_all[0] += float(tilt[use].double().sum())
                    tilt_all[1] += int(use.sum())
                    ring_est = torch.roll(ring_est, -1, dims=1)
                    ring_true = torch.roll(ring_true, -1, dims=1)
                    ring_tilt = torch.roll(ring_tilt, -1, dims=1)
                    ring_est[:, -1] = estimate[:, grav_ids]
                    ring_true[:, -1] = target[:, grav_ids]
                    ring_tilt[:, -1] = tilt
                if warmup:
                    action = warmup_action(adapter, teacher_agent, obs, estimate, target, live)
                else:
                    action = adapter.action(teacher_agent, adapter.inject_estimate(obs, estimate))
            else:
                action = adapter.action(teacher_agent, obs)

            # facing and speed, measured on the state the action was chosen in
            grad = ground_gradient(scanner)
            gnorm = grad.norm(dim=-1)
            yaw = robot.data.heading_w
            fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
            cosf = (grad * fwd).sum(-1) / gnorm.clamp_min(1e-6)
            on_face = gnorm > slope_ok
            vx = robot.data.root_lin_vel_b[:, 0]
            cmd_now = core.command_manager.get_command("base_velocity")
            cmd_vx = cmd_now[:, 0]
            if bool(active.any()):
                a = active
                track += torch.stack((
                    (cmd_now[a, :2] - robot.data.root_lin_vel_b[a, :2]).norm(dim=-1).double().sum(),
                    (cmd_now[a, 2] - robot.data.root_ang_vel_b[a, 2]).abs().double().sum(),
                    cmd_now[a, :2].norm(dim=-1).double().sum(), a.double().sum()))
            for name, mask in (("uphill", cosf > 0.34), ("downhill", cosf < -0.34), ("across", cosf.abs() <= 0.34)):
                m = mask & on_face & active
                if bool(m.any()):
                    sums[name] += torch.stack((cmd_vx[m].double().sum(), vx[m].double().sum(), m.double().sum()))

            if traj is not None:
                k = min(args_cli.traj_envs, n)
                traj.append(robot.data.body_pos_w[:k].cpu().numpy())
            obs, _, terminated, truncated, _ = env.step(action)
            length += active.long()
            term = terminated.flatten().bool()
            trunc = truncated.flatten().bool()
            done_now = active & (term | trunc)
            if t == args_cli.steps - 1:
                done_now = done_now | active
            if bool(done_now.any()):
                ids = done_now.nonzero(as_tuple=False).squeeze(-1)
                died[ids] = term[ids] & active[ids]
                if estimator is not None and not student:
                    e = ring_est[ids].cpu().numpy()
                    tr = ring_true[ids].cpu().numpy()
                    tl = ring_tilt[ids].cpu().numpy()
                    for j, i in enumerate(ids.tolist()):
                        k = min(int(length[i]), lw)
                        if k < 2 * args_cli.max_lag + 5:
                            lag = None
                        else:
                            lag = best_lag(e[j, -k:, :2], tr[j, -k:, :2], args_cli.max_lag)
                        ends.append((bool(died[i]), int(length[i]), lag, float(tl[j, -50:].mean())))
                active[ids] = False
                if history is not None:
                    history.reset(done_now)
            if not bool(active.any()):
                break

    deaths = int(died.sum())
    report = {
        "slope_ratio": args_cli.slope,
        "slope_deg": math.degrees(math.atan(args_cli.slope)),
        "task": args_cli.task,
        "teacher_checkpoint": str(Path(args_cli.teacher_checkpoint).resolve()),
        "estimator_checkpoint": args_cli.estimator_checkpoint,
        "gt_warmup": warmup,
        "num_envs": n,
        "steps": args_cli.steps,
        "vx_range": list(args_cli.vx_range),
        "vy_range": list(args_cli.vy_range),
        "wz_range": list(args_cli.wz_range),
        "resample_s": args_cli.resample_s,
        "track_vxy_err": float(track[0] / track[3].clamp_min(1)),
        "track_wz_err": float(track[1] / track[3].clamp_min(1)),
        "cmd_vxy_mean": float(track[2] / track[3].clamp_min(1)),
        "deaths": deaths,
        "death_rate": 100.0 * deaths / n,
        "facing": {},
    }
    for name in FACINGS:
        c, a, k = (float(x) for x in sums[name].cpu())
        report["facing"][name] = {
            "robot_steps": int(k),
            "cmd": c / k if k else None,
            "actual": a / k if k else None,
            "ratio": a / c if c else None,
        }
    report["student"] = student
    if estimator is not None and not student:
        report["tilt_error_deg_mean"] = tilt_all[0] / max(tilt_all[1], 1)
        for label, sel in (("deaths", True), ("survivors", False)):
            rows = [r for r in ends if r[0] == sel]
            lags = [r[2] for r in rows if r[2] is not None]
            report[label] = {
                "n": len(rows),
                "tilt_err_last1s_deg_mean": float(np.mean([r[3] for r in rows])) if rows else None,
                "grav_lag_steps_median": float(np.median(lags)) if lags else None,
                "grav_lag_steps_mean": float(np.mean(lags)) if lags else None,
                "grav_lag_hist": np.bincount(np.asarray(lags, dtype=int), minlength=args_cli.max_lag + 1).tolist() if lags else None,
            }
    print(f"[straight slope {args_cli.slope}] " + json.dumps(report), flush=True)
    if traj is not None:
        pos = np.stack(traj)  # (T, k, B, 3)
        lo = pos[..., :2].reshape(-1, 2).min(axis=0) - 3.0
        hi = pos[..., :2].reshape(-1, 2).max(axis=0) + 3.0
        from isaaclab.terrains import TerrainGenerator

        mesh = TerrainGenerator(cfg=env_cfg.scene.terrain.terrain_generator, device="cpu").terrain_mesh
        v = np.asarray(mesh.vertices)
        f = np.asarray(mesh.faces)
        keep = (v[:, 0] > lo[0]) & (v[:, 0] < hi[0]) & (v[:, 1] > lo[1]) & (v[:, 1] < hi[1])
        fk = f[keep[f].all(axis=1)]
        remap = -np.ones(len(v), dtype=np.int64)
        remap[keep] = np.arange(int(keep.sum()))
        np.savez_compressed(
            args_cli.traj, pos=pos.astype(np.float32), body_names=np.array(robot.body_names),
            verts=v[keep].astype(np.float32), faces=remap[fk], died=died[: pos.shape[1]].cpu().numpy(),
            length=length[: pos.shape[1]].cpu().numpy(), cmd_vx=cmd_vx[: pos.shape[1]].cpu().numpy(),
            slope=args_cli.slope, dt=core.step_dt,
        )
        print(f"wrote {args_cli.traj}", flush=True)
    if args_cli.output and not args_cli.video:
        out = Path(args_cli.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
