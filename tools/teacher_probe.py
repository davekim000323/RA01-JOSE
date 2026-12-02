"""Pre-training probe of a frozen teacher: which state channels it is sensitive to.

Implements the computable terms of the distill-vs-estimate predictor
(jose-extension/theory-estimation-vs-distillation.md, section 10.4) from teacher
rollouts alone, with no estimator and no student:

* per-channel sensitivity E||d pi / d s_c||^2 and its share of the total, from
  which rho (the deducible share) follows for any split of the channels,
* L_pi, the spectral norm of the action Jacobian in the 9 state channels,
* per-channel curvature (second difference) as the beta of the Jensen bound,
* the Jensen gap Gamma measured directly, ||pi(mean s) - mean pi(s)||^2, for
  gravity tilt spread and velocity spread of chosen sizes,
* the first-order action change from a constant error of chosen size,
* d_P proxies, the actor parameter count and two effective ranks of the action
  Jacobian over visited states (input directions used, and variation of the
  Jacobian across states).

Optionally, ``--estimator-checkpoints`` adds the decomposition that tests the
probe: the action error caused by each channel of a trained estimator's actual
error, one channel at a time, on the same teacher-driven states.

The teacher drives the robot from the true state throughout. Every history slot
of the three estimated terms is overwritten with the same value (constant hold)
for both the reference and the perturbed observation, so each difference comes
from the perturbation alone.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Frozen-teacher sensitivity probe")
parser.add_argument("--task", default="Isaac-G1-PPO-Walk-SteepSlope-Estimator-JOSE-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--teacher-checkpoint", dest="teacher_checkpoint", required=True)
parser.add_argument("--slope", type=float, default=None,
                    help="Fixed-slope terrain (rise over run). Omit to keep the task's own terrain")
parser.add_argument("--num-envs", dest="num_envs", type=int, default=256)
parser.add_argument("--warmup-steps", dest="warmup_steps", type=int, default=100)
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--probe-every", dest="probe_every", type=int, default=20)
parser.add_argument("--jacobian-envs", dest="jacobian_envs", type=int, default=32,
                    help="Envs per probe step used for the full-observation Jacobian (effective rank)")
parser.add_argument("--jensen-samples", dest="jensen_samples", type=int, default=16)
parser.add_argument("--tilt-deg", dest="tilt_deg", type=float, nargs="*", default=[1.0, 2.0, 4.0, 8.0])
parser.add_argument("--vel-ms", dest="vel_ms", type=float, nargs="*", default=[0.05, 0.1, 0.2])
parser.add_argument("--estimator-checkpoints", dest="estimator_checkpoints", nargs="*", default=[])
parser.add_argument("--seed", type=int, default=20042)
parser.add_argument("--output", required=True)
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
from jose.estimator.pipeline import HistoryBuffer, adapter_input_options, load_estimator  # noqa: E402
from jose.ppo_walk.terrain_env_cfg import fixed_slope_terrain_cfg  # noqa: E402
from jose.schema import ppo_walk_history_target_indices, ppo_walk_target_scales  # noqa: E402
from jose.skrl_compat import force_skrl_isaaclab_reset  # noqa: E402
from jose.teacher_setup import build_env_and_teacher, teacher_policy_module  # noqa: E402

GROUPS = {"lin_vel": [0, 1, 2], "ang_vel": [3, 4, 5], "gravity": [6, 7, 8]}
FD_STEP = {"lin_vel": 0.02, "ang_vel": 0.05, "gravity": 0.01}


def _effective_rank(matrix: torch.Tensor) -> float:
    """Roy and Vetterli (2007) entropy effective rank of a matrix."""
    s = torch.linalg.svdvals(matrix.double())
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def _random_unit_horizontal(count: int, device) -> torch.Tensor:
    angle = 2.0 * math.pi * torch.rand(count, device=device)
    return torch.stack((torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)), dim=-1)


def _rotate(vectors, axes, angle):
    cos, sin = torch.cos(angle).unsqueeze(-1), torch.sin(angle).unsqueeze(-1)
    cross = torch.cross(axes, vectors, dim=-1)
    dot = (axes * vectors).sum(dim=-1, keepdim=True)
    return vectors * cos + cross * sin + axes * dot * (1.0 - cos)


class Probe:
    def __init__(self, adapter, teacher):
        self.adapter = adapter
        self.teacher = teacher
        self.idx = torch.as_tensor(ppo_walk_history_target_indices(), dtype=torch.long)
        self.scales = torch.as_tensor(ppo_walk_target_scales(), dtype=torch.float32)

    def inject(self, obs, state):
        frames = len(self.idx) // state.shape[-1]
        out = obs.clone()
        out[:, self.idx.to(obs.device)] = (state * self.scales.to(obs.device)).repeat(1, frames)
        return out

    def act(self, obs, state):
        with torch.no_grad():
            return self.adapter.action(self.teacher, self.inject(obs, state))


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    if args_cli.slope is not None:
        env_cfg.scene.terrain.terrain_generator = fixed_slope_terrain_cfg(args_cli.slope)
        env_cfg.scene.terrain.max_init_terrain_level = None
        if getattr(env_cfg, "curriculum", None) is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
            env_cfg.curriculum.terrain_levels = None
    env, teacher = build_env_and_teacher(
        args_cli.task, "ppo_walk", env_cfg, agent_cfg,
        str(Path(args_cli.teacher_checkpoint).resolve()), args_cli.device, seed=args_cli.seed,
    )
    teacher.enable_training_mode(False, apply_to_models=True)
    adapter = make_policy_adapter("ppo_walk", env, "all")
    probe = Probe(adapter, teacher)

    estimators = []
    for path in args_cli.estimator_checkpoints:
        est, payload = load_estimator(path, args_cli.device)
        est_adapter = make_policy_adapter("ppo_walk", env, payload["joint_preset"], **adapter_input_options(payload))
        estimators.append({
            "name": Path(path).parent.name, "model": est, "adapter": est_adapter, "type": payload["model_config"]["type"],
            "window": payload["window"], "history": None,
            "sq_err": {g: 0.0 for g in GROUPS}, "act_err": {g: 0.0 for g in GROUPS}, "act_err_all": 0.0, "n": 0,
        })

    sens = {g: [] for g in GROUPS}          # per-sample ||J_g||_F^2
    curv = {g: [] for g in GROUPS}          # per-sample ||second difference||, per unit^2
    lip = []                                # spectral norm of the 29x9 Jacobian
    jensen = {f"tilt_{d}": [] for d in args_cli.tilt_deg}
    jensen.update({f"vel_{v}": [] for v in args_cli.vel_ms})
    bias = {f"tilt_{d}": [] for d in args_cli.tilt_deg}
    bias.update({f"vel_{v}": [] for v in args_cli.vel_ms})
    state_samples = []
    jac_rows = []                           # full-observation Jacobians for the effective rank
    jac_grad_ok = True

    force_skrl_isaaclab_reset(env)
    obs, _ = env.reset()
    total = args_cli.warmup_steps + args_cli.steps
    for step in range(total):
        true_state = adapter.estimator_target()
        for item in estimators:
            frame = item["adapter"].estimator_input()
            if item["history"] is None:
                item["history"] = HistoryBuffer(obs.shape[0], item["window"], item["adapter"].input_dim, obs.device)
            seq = item["history"].push(frame)
            with torch.no_grad():
                item["estimate"] = item["model"].predict(frame if item["type"].upper() == "MLP" else seq)
        probing = step >= args_cli.warmup_steps and (step - args_cli.warmup_steps) % args_cli.probe_every == 0
        if probing:
            alive = adapter.core_env.episode_length_buf > 20
            base = probe.act(obs, true_state)
            state_samples.append(true_state[alive].cpu())
            # Central differences per channel give the 29x9 Jacobian.
            cols = []
            for group, ids in GROUPS.items():
                h = FD_STEP[group]
                group_sq = torch.zeros(obs.shape[0], device=obs.device)
                group_curv = torch.zeros(obs.shape[0], device=obs.device)
                for i in ids:
                    plus, minus = true_state.clone(), true_state.clone()
                    plus[:, i] += h
                    minus[:, i] -= h
                    a_p, a_m = probe.act(obs, plus), probe.act(obs, minus)
                    col = (a_p - a_m) / (2 * h)
                    cols.append(col)
                    group_sq += col.square().sum(-1)
                    group_curv += ((a_p + a_m - 2 * base) / (h * h)).norm(dim=-1)
                sens[group].append(group_sq[alive].cpu())
                curv[group].append((group_curv / len(ids))[alive].cpu())
            jac = torch.stack(cols, dim=-1)  # (envs, 29, 9)
            lip.append(torch.linalg.matrix_norm(jac[alive], ord=2).cpu())
            # Jensen gap and constant-error action change, gravity tilt.
            for d in args_cli.tilt_deg:
                acts, grav = [], []
                for _ in range(args_cli.jensen_samples):
                    s = true_state.clone()
                    axes = _random_unit_horizontal(obs.shape[0], obs.device)
                    angle = math.radians(d) * torch.randn(obs.shape[0], device=obs.device)
                    s[:, 6:9] = _rotate(s[:, 6:9], axes, angle)
                    acts.append(probe.act(obs, s))
                    grav.append(s[:, 6:9])
                mean_state = true_state.clone()
                mean_state[:, 6:9] = torch.nn.functional.normalize(torch.stack(grav).mean(0), dim=-1)
                gap = (probe.act(obs, mean_state) - torch.stack(acts).mean(0)).square().sum(-1)
                jensen[f"tilt_{d}"].append(gap[alive].cpu())
                s = true_state.clone()
                s[:, 6:9] = _rotate(s[:, 6:9], _random_unit_horizontal(obs.shape[0], obs.device),
                                    torch.full((obs.shape[0],), math.radians(d), device=obs.device))
                bias[f"tilt_{d}"].append((probe.act(obs, s) - base).square().sum(-1)[alive].cpu())
            for v in args_cli.vel_ms:
                acts = []
                for _ in range(args_cli.jensen_samples):
                    s = true_state.clone()
                    s[:, 0:2] += v * torch.randn_like(s[:, 0:2])
                    acts.append(probe.act(obs, s))
                gap = (base - torch.stack(acts).mean(0)).square().sum(-1)
                jensen[f"vel_{v}"].append(gap[alive].cpu())
                s = true_state.clone()
                s[:, 0:3] += v * _random_unit_horizontal(obs.shape[0], obs.device)
                bias[f"vel_{v}"].append((probe.act(obs, s) - base).square().sum(-1)[alive].cpu())
            # Full-observation Jacobian by autograd on a subset, for the effective ranks.
            if jac_grad_ok:
                try:
                    sub = probe.inject(obs, true_state)[: args_cli.jacobian_envs].detach().clone()
                    full = obs.clone()
                    rows = []
                    for k in range(base.shape[-1]):
                        x = sub.clone().requires_grad_(True)
                        full_k = full.clone()
                        full_k[: x.shape[0]] = x
                        with torch.enable_grad():
                            a = adapter.action(teacher, full_k)[: x.shape[0], k].sum()
                            (g,) = torch.autograd.grad(a, x)
                        rows.append(g)
                    jac_rows.append(torch.stack(rows, dim=1).cpu())  # (n, 29, obs)
                except RuntimeError as error:
                    print(f"[probe] full Jacobian by autograd unavailable ({error}); skipping effective rank", flush=True)
                    jac_grad_ok = False
            for item in estimators:
                est = item["estimate"]
                full_err = (probe.act(obs, est) - base).square().sum(-1)
                item["act_err_all"] += float(full_err[alive].sum())
                for group, ids in GROUPS.items():
                    s = true_state.clone()
                    s[:, ids] = est[:, ids]
                    item["act_err"][group] += float((probe.act(obs, s) - base).square().sum(-1)[alive].sum())
                    item["sq_err"][group] += float((est[:, ids] - true_state[:, ids]).square().sum(-1)[alive].sum())
                item["n"] += int(alive.sum())
        with torch.no_grad():
            action = adapter.action(teacher, obs)
        obs, _, terminated, truncated, _ = env.step(action)
        done = (terminated | truncated).flatten()
        for item in estimators:
            if done.any():
                item["history"].reset(done)

    def mean(values):
        return float(torch.cat(values).double().mean())

    sens_mean = {g: mean(v) for g, v in sens.items()}
    total_sens = sum(sens_mean.values())
    states = torch.cat(state_samples)
    cov = torch.cov(states.T.double())
    report = {
        "task": args_cli.task,
        "slope": args_cli.slope,
        "teacher_checkpoint": str(Path(args_cli.teacher_checkpoint).resolve()),
        "samples": int(states.shape[0]),
        "sensitivity_sq": sens_mean,
        "sensitivity_share": {g: v / total_sens for g, v in sens_mean.items()},
        "rho_if_gravity_undeducible": 1.0 - sens_mean["gravity"] / total_sens,
        "rho_if_velocity_undeducible": 1.0 - sens_mean["lin_vel"] / total_sens,
        "lipschitz_state_mean": mean(lip),
        "lipschitz_state_p95": float(torch.quantile(torch.cat(lip).double(), 0.95)),
        "curvature_beta_mean": {g: mean(v) for g, v in curv.items()},
        "state_cov_trace": {g: float(cov[ids][:, ids].trace()) for g, ids in GROUPS.items()},
        "gamma_bound_second_order": {
            g: (0.5 * mean(curv[g]) * float(cov[ids][:, ids].trace())) ** 2 for g, ids in GROUPS.items()
        },
        "jensen_gap_measured": {k: mean(v) for k, v in jensen.items()},
        "constant_error_action_change": {k: mean(v) for k, v in bias.items()},
        "fd_step": FD_STEP,
    }
    policy = teacher_policy_module(teacher)
    if policy is not None:
        report["d_P_actor_parameters"] = int(sum(p.numel() for p in policy.parameters()))
    if jac_rows:
        jac_all = torch.cat(jac_rows)  # (n, 29, obs)
        report["d_P_effective_rank_input_directions"] = _effective_rank(jac_all.reshape(-1, jac_all.shape[-1]))
        report["d_P_effective_rank_jacobian_variation"] = _effective_rank(jac_all.reshape(jac_all.shape[0], -1))
        report["jacobian_samples"] = int(jac_all.shape[0])
    if estimators:
        report["estimators"] = {}
        for item in estimators:
            n = max(item["n"], 1)
            report["estimators"][item["name"]] = {
                "d_F_parameters": int(sum(p.numel() for p in item["model"].parameters())),
                "action_error_sq_all": item["act_err_all"] / n,
                "action_error_sq_by_channel": {g: v / n for g, v in item["act_err"].items()},
                "state_error_sq_by_channel": {g: v / n for g, v in item["sq_err"].items()},
            }
    out = Path(args_cli.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"wrote {out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
