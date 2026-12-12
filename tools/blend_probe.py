"""Blend probe: how far along the line from the teacher's input (or action) to the estimator's can we go?

Same harness as tools/probe_teacher.py (steep teacher, fixed slope, groups of
robots side by side, first-episode deaths). Each group is one (checkpoint,
alpha) pair.

- JOSE checkpoint (9-D output): the teacher reads s_in = s + alpha (s_hat - s),
  injected through the adapter's 5-frame history ring exactly as in closed loop.
- Student checkpoint (29-D action output): the robot executes
  a = a_T + alpha (a_S - a_T), with a_T the teacher's action on the true state.

Every estimator runs on every robot (its own history buffer), so the in-loop
gravity error of s_hat is logged for JOSE groups. JOSE_GT_WARMUP applies as in
evaluation: alpha is 0 for the first W steps of the episode.

    python tools/blend_probe.py --headless --slope 0.4 --commands straight \
        --checkpoints arm:round:path ... --output blend_s0.4.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--slope", type=float, required=True)
parser.add_argument("--task", default="Isaac-G1-PPO-Walk-SteepSlope-Estimator-JOSE-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--teacher-checkpoint", dest="teacher_checkpoint", required=True)
parser.add_argument("--checkpoints", nargs="+", required=True, help="label:round:path")
parser.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
parser.add_argument("--per-condition", dest="per_condition", type=int, default=96)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--commands", choices=("straight", "random"), default="straight")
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
from jose.estimator.pipeline import (  # noqa: E402
    HistoryBuffer, adapter_input_options, gravity_tilt_error_deg, gt_warmup_steps, load_estimator,
)
from jose.skrl_compat import force_skrl_isaaclab_reset  # noqa: E402
from jose.teacher_setup import build_env_and_teacher  # noqa: E402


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


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    from jose.ppo_walk.terrain_env_cfg import fixed_slope_terrain_cfg

    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    specs = []
    for s in args_cli.checkpoints:
        label, rnd, path = s.split(":", 2)
        specs.append((label, int(rnd), path))
    groups = [(k, a) for k in range(len(specs)) for a in args_cli.alphas]
    n = args_cli.per_condition * len(groups)
    env_cfg.scene.num_envs = n
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.scene.terrain.terrain_generator = fixed_slope_terrain_cfg(args_cli.slope)
    env_cfg.scene.terrain.max_init_terrain_level = None
    if getattr(env_cfg, "curriculum", None) is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
        env_cfg.curriculum.terrain_levels = None
    if args_cli.commands == "straight":
        straight_commands(env_cfg, env_cfg.episode_length_s)
    env, teacher = build_env_and_teacher(
        args_cli.task, "ppo_walk", env_cfg, agent_cfg, str(Path(args_cli.teacher_checkpoint).resolve()),
        args_cli.device, seed=args_cli.seed,
    )
    base = make_policy_adapter("ppo_walk", env, "all")
    schema = base.schema
    target_dim = schema.estimator_target_dim
    models = []
    for label, rnd, path in specs:
        est, payload = load_estimator(path, args_cli.device)
        est.eval()
        ad = make_policy_adapter("ppo_walk", env, payload["joint_preset"], **adapter_input_options(payload))
        student = payload["model_config"].get("output_dim") != target_dim
        models.append(dict(label=label, round=rnd, path=path, est=est, adapter=ad, student=student,
                           window=int(payload["window"]), mlp=payload["model_config"]["type"].upper() == "MLP"))
        print(f"loaded {label} r{rnd} student={student} input={ad.input_dim} window={payload['window']}")
    teacher.enable_training_mode(False, apply_to_models=True)
    warmup = gt_warmup_steps()
    force_skrl_isaaclab_reset(env)
    obs, _ = env.reset()
    dev = obs.device
    gid = torch.arange(n, device=dev) % len(groups)
    kid = torch.tensor([g[0] for g in groups], device=dev)[gid]
    alpha = torch.tensor([g[1] for g in groups], device=dev)[gid]
    is_student = torch.tensor([models[g[0]]["student"] for g in groups], device=dev)[gid]
    for m in models:
        m["hist"] = HistoryBuffer(n, m["window"], m["adapter"].input_dim, dev)
    active = torch.ones(n, dtype=torch.bool, device=dev)
    died = torch.zeros(n, dtype=torch.bool, device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    gsum = torch.zeros(n, device=dev, dtype=torch.float64)
    gcnt = torch.zeros(n, device=dev, dtype=torch.float64)
    with torch.inference_mode():
        for t in range(args_cli.steps):
            true = base.estimator_target()
            live = (length >= warmup) & active
            a_eff = torch.where(live, alpha, torch.zeros_like(alpha))
            s_hat = true.clone()
            a_s = None
            for k, m in enumerate(models):
                frame = m["adapter"].estimator_input()
                seq = m["hist"].push(frame)
                out = m["est"].predict(frame if m["mlp"] else seq)
                mine = kid == k
                if m["student"]:
                    if a_s is None:
                        a_s = torch.zeros((n, out.shape[-1]), device=dev, dtype=out.dtype)
                    a_s[mine] = out[mine]
                else:
                    s_hat[mine] = out[mine]
                    err = gravity_tilt_error_deg(out, true, schema)
                    use = mine & live
                    gsum[use] += err[use].double()
                    gcnt[use] += 1
            s_in = true + torch.where(is_student[:, None], torch.zeros_like(a_eff)[:, None], a_eff[:, None]) * (s_hat - true)
            a_t = base.action(teacher, base.inject_estimate(obs, s_in))
            if a_s is not None:
                w = torch.where(is_student, a_eff, torch.zeros_like(a_eff))[:, None]
                action = a_t + w * (a_s - a_t)
            else:
                action = a_t
            obs, _, term, trunc, _ = env.step(action)
            length += active.long()
            term = term.flatten().bool()
            trunc = trunc.flatten().bool()
            died |= active & term
            active &= ~(term | trunc)
            if not bool(active.any()):
                break

    rows = []
    for i, (k, a) in enumerate(groups):
        msk = gid == i
        m = models[k]
        g = None if m["student"] else float(gsum[msk].sum() / gcnt[msk].sum().clamp_min(1))
        rows.append({"arm": m["label"], "round": m["round"], "student": m["student"], "alpha": a,
                     "robots": int(msk.sum()), "deaths": int(died[msk].sum()),
                     "death_rate": 100.0 * float(died[msk].float().mean()),
                     "episode_length_mean": float(length[msk].float().mean()), "grav_err_deg": g,
                     "checkpoint": m["path"]})
    report = {"slope_ratio": args_cli.slope, "slope_deg": math.degrees(math.atan(args_cli.slope)),
              "task": args_cli.task, "commands": args_cli.commands, "gt_warmup": warmup,
              "teacher_checkpoint": args_cli.teacher_checkpoint, "steps": args_cli.steps, "rows": rows}
    Path(args_cli.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args_cli.output).write_text(json.dumps(report, indent=2))
    for r in rows:
        print(f"{r['arm']:28s} r{r['round']:<3d} a={r['alpha']:.2f} deaths {r['deaths']:3d}/{r['robots']}"
              f" ({r['death_rate']:5.1f}%) len {r['episode_length_mean']:6.1f} grav {r['grav_err_deg']}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
