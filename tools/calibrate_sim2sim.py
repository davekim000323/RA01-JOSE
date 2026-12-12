"""Sim-to-Sim Unsupervised Body-Adapter Recalibration Test on G1.

Tests whether freezing SharedPhysicsCore + TeacherHead + NextJointPredictor and
updating ONLY the thin BodyAdapter on 1 minute (3,000 steps) of unlabeled proprioceptive
data recovers closed-loop slope stability when a robot ages (weaker motors, extra friction).

Usage:
    python tools/calibrate_sim2sim.py --headless --slope 0.4 \
        --teacher-checkpoint <path> --estimator-checkpoint <modular_ckpt> \
        --kp-scale 0.80 --kd-scale 1.25 --calib-steps 3000 --output logs/jose_g1/calib_s04.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="JOSE sim-to-sim unsupervised BodyAdapter recalibration")
parser.add_argument("--slope", type=float, default=0.4)
parser.add_argument("--task", default="Isaac-G1-PPO-Walk-SteepSlope-Estimator-JOSE-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--teacher-checkpoint", dest="teacher_checkpoint", required=True)
parser.add_argument("--estimator-checkpoint", dest="estimator_checkpoint", required=True)
parser.add_argument("--kp-scale", dest="kp_scale", type=float, default=0.80, help="Degraded motor stiffness multiplier")
parser.add_argument("--kd-scale", dest="kd_scale", type=float, default=1.25, help="Degraded damping/friction multiplier")
parser.add_argument("--calib-steps", dest="calib_steps", type=int, default=3000, help="Unlabeled proprioception steps (~60s at 50Hz)")
parser.add_argument("--calib-grad-steps", dest="calib_grad_steps", type=int, default=80)
parser.add_argument("--calib-lr", dest="calib_lr", type=float, default=5.0e-4)
parser.add_argument("--num-envs", dest="num_envs", type=int, default=256)
parser.add_argument("--eval-steps", dest="eval_steps", type=int, default=1000)
parser.add_argument("--seed", type=int, default=20042)
parser.add_argument("--output", required=True)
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
from jose.estimator.modular import ModularJOSE  # noqa: E402
from jose.estimator.pipeline import (  # noqa: E402
    HistoryBuffer, adapter_input_options, gravity_tilt_error_deg, gt_warmup_steps, load_estimator, warmup_action,
)
from jose.ppo_walk.terrain_env_cfg import fixed_slope_terrain_cfg  # noqa: E402
from jose.skrl_compat import force_skrl_isaaclab_reset  # noqa: E402
from jose.teacher_setup import build_env_and_teacher  # noqa: E402


def _straight_commands(env_cfg, episode_s: float) -> None:
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (0.3, 1.0)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.0
    if hasattr(cmd, "rel_heading_envs"):
        cmd.rel_heading_envs = 0.0
    cmd.resampling_time_range = (episode_s + 100.0, episode_s + 100.0)


def _eval_once(env, adapter, teacher, estimator, window: int, steps: int, warmup: int) -> dict:
    force_skrl_isaaclab_reset(env)
    obs, _ = env.reset()
    n, dev = obs.shape[0], obs.device
    history = HistoryBuffer(n, window, adapter.input_dim, dev)
    active = torch.ones(n, dtype=torch.bool, device=dev)
    died = torch.zeros(n, dtype=torch.bool, device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    tilt_sum, tilt_cnt = 0.0, 0
    with torch.inference_mode():
        for _ in range(steps):
            frame = adapter.estimator_input()
            target = adapter.estimator_target()
            seq = history.push(frame)
            est = estimator.predict(seq)
            live = length >= warmup
            tilt = gravity_tilt_error_deg(est, target, adapter.schema)
            if tilt is not None:
                use = active & live
                tilt_sum += float(tilt[use].double().sum())
                tilt_cnt += int(use.sum())
            action = warmup_action(adapter, teacher, obs, est, target, live) if warmup else adapter.action(
                teacher, adapter.inject_estimate(obs, est)
            )
            obs, _, term, trunc, _ = env.step(action)
            length += active.long()
            term = term.flatten().bool()
            trunc = trunc.flatten().bool()
            done = active & (term | trunc)
            if bool(done.any()):
                died |= active & term
                active &= ~done
                history.reset(done)
            if not bool(active.any()):
                break
    return {
        "death_rate": 100.0 * float(died.float().mean()),
        "deaths": int(died.sum()),
        "robots": int(n),
        "episode_length_mean": float(length.float().mean()),
        "tilt_error_deg_mean": tilt_sum / max(tilt_cnt, 1),
    }


def _collect_unlabeled_transitions(env, adapter, teacher, estimator, window: int, target_steps: int, warmup: int):
    """Collect (history_t, action_t, next_joint_state_{t+1}) with zero privileged labels."""
    force_skrl_isaaclab_reset(env)
    obs, _ = env.reset()
    n, dev = obs.shape[0], obs.device
    history = HistoryBuffer(n, window, adapter.input_dim, dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    h_buf, a_buf, nj_buf = [], [], []
    collected = 0
    with torch.inference_mode():
        while collected < target_steps:
            frame = adapter.estimator_input()
            target = adapter.estimator_target()
            seq = history.push(frame)
            est = estimator.predict(seq)
            live = length >= warmup
            action = warmup_action(adapter, teacher, obs, est, target, live) if warmup else adapter.action(
                teacher, adapter.inject_estimate(obs, est)
            )
            obs, _, term, trunc, _ = env.step(action)
            done = (term | trunc).flatten().bool()
            q_next, dq_next, _ = adapter.core_env.get_estimator_joint_state()
            nj = torch.cat((q_next, dq_next), dim=-1)
            valid = (~done) & (length >= window)
            if bool(valid.any()):
                h_buf.append(seq[valid].cpu())
                a_buf.append(action[valid].cpu())
                nj_buf.append(nj[valid].cpu())
                collected += int(valid.sum())
            length = torch.where(done, torch.zeros_like(length), length + 1)
            if bool(done.any()):
                history.reset(done)
    H = torch.cat(h_buf, dim=0)[:target_steps]
    A = torch.cat(a_buf, dim=0)[:target_steps]
    NJ = torch.cat(nj_buf, dim=0)[:target_steps]
    return H, A, NJ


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
    _straight_commands(env_cfg, env_cfg.episode_length_s)

    env, teacher = build_env_and_teacher(
        args_cli.task, "ppo_walk", env_cfg, agent_cfg,
        str(Path(args_cli.teacher_checkpoint).resolve()), args_cli.device, seed=args_cli.seed,
    )
    estimator, payload = load_estimator(args_cli.estimator_checkpoint, args_cli.device)
    if not isinstance(estimator, ModularJOSE):
        raise RuntimeError(f"Expected ModularJOSE checkpoint, got {type(estimator).__name__}")
    adapter = make_policy_adapter("ppo_walk", env, payload["joint_preset"], **adapter_input_options(payload))
    window = int(payload["window"])
    warmup = gt_warmup_steps()
    teacher.enable_training_mode(False, apply_to_models=True)

    # 1. Nominal evaluation + fit NextJointPredictor on nominal sim if not yet fitted
    nominal_eval = _eval_once(env, adapter, teacher, estimator, window, args_cli.eval_steps, warmup)
    H_nom, A_nom, NJ_nom = _collect_unlabeled_transitions(env, adapter, teacher, estimator, window, 12000, warmup)
    fit_stats = estimator.fit_next_joint_head(H_nom, A_nom, NJ_nom, epochs=25)

    # 2. Degrade robot motors (simulating motor aging / thermal droop + extra friction)
    robot = adapter.core_env.scene["robot"]
    kp_orig = robot.data.joint_stiffness.clone()
    kd_orig = robot.data.joint_damping.clone()
    robot.write_joint_stiffness_to_sim(kp_orig * args_cli.kp_scale)
    robot.write_joint_damping_to_sim(kd_orig * args_cli.kd_scale)

    degraded_before = _eval_once(env, adapter, teacher, estimator, window, args_cli.eval_steps, warmup)

    # 3. Unsupervised 1-minute BodyAdapter recalibration (Core + TeacherHead + NextJointPredictor FROZEN)
    H_deg, A_deg, NJ_deg = _collect_unlabeled_transitions(env, adapter, teacher, estimator, window, args_cli.calib_steps, warmup)
    calib_stats = estimator.calibrate_adapter_unsupervised(
        H_deg, A_deg, NJ_deg, steps=args_cli.calib_grad_steps, lr=args_cli.calib_lr,
    )

    # 4. Re-evaluate closed-loop on degraded robot after recalibration
    degraded_after = _eval_once(env, adapter, teacher, estimator, window, args_cli.eval_steps, warmup)

    report = {
        "slope_ratio": args_cli.slope,
        "slope_deg": math.degrees(math.atan(args_cli.slope)),
        "kp_scale": args_cli.kp_scale,
        "kd_scale": args_cli.kd_scale,
        "nominal_eval": nominal_eval,
        "next_joint_fit": fit_stats,
        "degraded_before_calib": degraded_before,
        "calibration": calib_stats,
        "degraded_after_calib": degraded_after,
    }
    out = Path(args_cli.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
