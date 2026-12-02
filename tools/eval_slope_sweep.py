"""Evaluate the teacher and JOSE estimators on terrain of one fixed slope.

Every tile is a pyramid or inverted pyramid of exactly ``--slope`` (rise over
run), so the result is a function of slope alone, not of where a curriculum
happened to leave the robots. One process evaluates one slope, because Isaac Sim
builds the scene once per process. Loop over slopes from a shell, e.g.

    for s in 0.0 0.1 0.2 0.3 0.4 0.5; do
      python tools/eval_slope_sweep.py --slope $s --headless \\
        --teacher-checkpoint <model.pt> \\
        --estimator-checkpoints logs/jose_g1/estimators/slope_*_seed42/best_estimator.pt \\
        --output logs/jose_g1/slope_sweep/slope_$s.json
    done

For each estimator it reports the closed-loop episode metrics (death rate,
episode length, tilt error) and the command-grid metrics (tracking error,
survival, gravity RMSE, tilt error). The teacher on ground-truth state is
reported on the same grid as the reference.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="JOSE fixed-slope evaluation")
parser.add_argument("--slope", type=float, required=True, help="Slope ratio (rise over run), e.g. 0.3")
parser.add_argument(
    "--no-terrain-override", dest="no_terrain_override", action="store_true",
    help="Keep the task's own terrain and curriculum (diagnostic: reproduces the training-time evaluation)",
)
parser.add_argument("--task", default="Isaac-G1-PPO-Walk-Slope-Estimator-JOSE-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--teacher-checkpoint", dest="teacher_checkpoint", required=True)
parser.add_argument("--estimator-checkpoints", dest="estimator_checkpoints", nargs="*", default=[])
parser.add_argument("--num-envs", dest="num_envs", type=int, default=256)
parser.add_argument("--eval-episodes", dest="eval_episodes", type=int, default=200)
parser.add_argument("--max-episode-steps", dest="max_episode_steps", type=int, default=1000)
parser.add_argument("--grid-settle-s", dest="grid_settle_s", type=float, default=1.0)
parser.add_argument("--grid-measure-s", dest="grid_measure_s", type=float, default=4.0)
parser.add_argument("--seed", type=int, default=10042)
parser.add_argument("--output", required=True)
parser.add_argument("--keep-terrain", dest="keep_terrain", action="store_true",
                    help="Diagnostic: keep the task's terrain but still drop the terrain curriculum term")
parser.add_argument(
    "--oracle-perturb", dest="oracle_perturb", nargs="*", default=[],
    help="Teacher-tolerance diagnostic. Extra oracle runs with a controlled error added to the "
    "true state, e.g. tilt:2 (constant 2 deg gravity tilt per episode), linvel:0.1 (constant "
    "0.1 m/s horizontal velocity bias per episode), angvel:0.2 (white noise, rad/s), tiltnoise:2 "
    "(white tilt noise, deg).",
)
parser.add_argument(
    "--swap-true", dest="swap_true", nargs="*", default=[],
    help="Channel diagnostic. Extra closed-loop runs per estimator with one channel group "
    "replaced by the true value: grav, linvel, angvel, or a '+' join such as grav+linvel.",
)
parser.add_argument("--failure-window", dest="failure_window", type=int, default=0,
                    help="Report estimate error over the last N steps before each death (0 = off)")
parser.add_argument("--no-grid", dest="no_grid", action="store_true",
                    help="Skip the command-grid evaluation of the estimators (faster diagnostics)")
parser.add_argument("--oracle-only", dest="oracle_only", action="store_true",
                    help="Skip the estimator checkpoints (teacher-tolerance runs only)")
parser.add_argument("--keep-curriculum", dest="keep_curriculum", action="store_true",
                    help="Diagnostic: override the terrain but keep the terrain curriculum term")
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
    adapter_input_options,
    evaluate_estimator_closed_loop,
    evaluate_locomotion_grid,
    load_estimator,
)
from jose.ppo_walk.terrain_env_cfg import fixed_slope_terrain_cfg  # noqa: E402
from jose.teacher_setup import build_env_and_teacher  # noqa: E402


class _OracleEstimator(torch.nn.Module):
    """Returns the simulator's true target, so the closed loop runs through the
    same history, injection and ring-buffer path as a real estimator. A failure
    here is in the environment or the plumbing, never in an estimator."""

    def __init__(self, adapter):
        super().__init__()
        self._adapter = adapter

    def predict(self, _inputs):
        return self._adapter.estimator_target()


def _random_horizontal_unit(count: int, device) -> torch.Tensor:
    angle = 2.0 * math.pi * torch.rand(count, device=device)
    return torch.stack((torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)), dim=-1)


def _rotate(vectors: torch.Tensor, axes: torch.Tensor, angle_rad: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation of each vector about its unit axis."""
    cos = torch.cos(angle_rad).unsqueeze(-1)
    sin = torch.sin(angle_rad).unsqueeze(-1)
    cross = torch.cross(axes, vectors, dim=-1)
    dot = (axes * vectors).sum(dim=-1, keepdim=True)
    return vectors * cos + cross * sin + axes * dot * (1.0 - cos)


class _PerturbedOracle(_OracleEstimator):
    """True state plus a controlled error, to measure how much error the teacher
    tolerates at a given slope. Bias modes draw a new direction per episode."""

    def __init__(self, adapter, mode: str, magnitude: float):
        super().__init__(adapter)
        names = tuple(adapter.schema.estimator_target_names)
        self.mode = mode
        self.magnitude = magnitude
        self.grav = [names.index(f"projected_gravity_{a}") for a in "xyz"]
        self.lin = [names.index(f"base_lin_vel_{a}") for a in "xyz"]
        self.ang = [names.index(f"base_ang_vel_{a}") for a in "xyz"]
        self._dir = None

    def _directions(self, count: int, device) -> torch.Tensor:
        core = self._adapter.core_env
        if self._dir is None or self._dir.shape[0] != count:
            self._dir = _random_horizontal_unit(count, device)
        else:
            reset = core.episode_length_buf == 0
            if bool(reset.any()):
                self._dir[reset] = _random_horizontal_unit(int(reset.sum()), device)
        return self._dir

    def predict(self, _inputs):
        target = self._adapter.estimator_target().clone()
        count, device = target.shape[0], target.device
        if self.mode == "tilt":
            axes = self._directions(count, device)
            angle = torch.full((count,), math.radians(self.magnitude), device=device)
            target[:, self.grav] = _rotate(target[:, self.grav], axes, angle)
        elif self.mode == "tiltnoise":
            axes = _random_horizontal_unit(count, device)
            angle = math.radians(self.magnitude) * torch.randn(count, device=device)
            target[:, self.grav] = _rotate(target[:, self.grav], axes, angle)
        elif self.mode == "linvel":
            target[:, self.lin] = target[:, self.lin] + self.magnitude * self._directions(count, device)
        elif self.mode == "angvel":
            target[:, self.ang] = target[:, self.ang] + self.magnitude * torch.randn_like(target[:, self.ang])
        else:
            raise ValueError(f"Unknown perturbation mode {self.mode!r}")
        return target


class _ChannelSwap(torch.nn.Module):
    """An estimator whose chosen channel groups are replaced by the true state.
    If swapping one group in brings the death rate to the teacher's, that group
    is the one the estimator gets wrong."""

    GROUPS = {"grav": "projected_gravity_", "linvel": "base_lin_vel_", "angvel": "base_ang_vel_"}

    def __init__(self, estimator, adapter, groups: str):
        super().__init__()
        self.estimator = estimator
        self._adapter = adapter
        names = tuple(adapter.schema.estimator_target_names)
        self.ids = [names.index(self.GROUPS[g] + a) for g in groups.split("+") for a in "xyz"]

    def predict(self, inputs):
        estimate = self.estimator.predict(inputs).clone()
        estimate[:, self.ids] = self._adapter.estimator_target()[:, self.ids]
        return estimate


def _summary(closed: dict | None, grid: dict) -> dict:
    keys = tuple(k for k in (closed or {}) if k.startswith(("all_mean_", "death_last", "survive_last", "death_step", "failure_contexts"))) + (
        "death_rate", "episode_length_mean", "rmse", "target_rmse",
        "tilt_error_deg_mean", "tilt_error_deg_rmse",
    )
    out = {key: closed[key] for key in keys if closed and key in closed}
    for key, value in grid.items():
        if isinstance(value, (int, float, str, bool)) or key in ("grid_target_rmse",):
            out[f"grid/{key}" if not key.startswith("grid") else key] = value
    return out


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    override_terrain = not (args_cli.no_terrain_override or args_cli.keep_terrain)
    drop_curriculum = not (args_cli.no_terrain_override or args_cli.keep_curriculum)
    if override_terrain:
        env_cfg.scene.terrain.terrain_generator = fixed_slope_terrain_cfg(args_cli.slope)
        env_cfg.scene.terrain.max_init_terrain_level = None
    if drop_curriculum and getattr(env_cfg, "curriculum", None) is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
        env_cfg.curriculum.terrain_levels = None

    env, teacher_agent = build_env_and_teacher(
        args_cli.task, "ppo_walk", env_cfg, agent_cfg,
        str(Path(args_cli.teacher_checkpoint).resolve()), args_cli.device, seed=args_cli.seed,
    )
    report = {
        "slope_ratio": None if args_cli.no_terrain_override else args_cli.slope,
        "terrain_override": not (args_cli.no_terrain_override or args_cli.keep_terrain),
        "curriculum_dropped": not (args_cli.no_terrain_override or args_cli.keep_curriculum),
        "slope_deg": None if args_cli.no_terrain_override else math.degrees(math.atan(args_cli.slope)),
        "task": args_cli.task,
        "teacher_checkpoint": str(Path(args_cli.teacher_checkpoint).resolve()),
        "num_envs": args_cli.num_envs,
        "seed": args_cli.seed,
        "results": {},
    }

    base_adapter = make_policy_adapter("ppo_walk", env, "all")
    teacher_grid = evaluate_locomotion_grid(
        env, base_adapter, teacher_agent, None, "LSTM", 1,
        settle_s=args_cli.grid_settle_s, measure_s=args_cli.grid_measure_s, seed=args_cli.seed,
    )
    oracle_closed = evaluate_estimator_closed_loop(
        env, base_adapter, teacher_agent, _OracleEstimator(base_adapter), "LSTM", 1,
        args_cli.eval_episodes, args_cli.max_episode_steps, args_cli.seed,
        failure_window=args_cli.failure_window,
    )
    report["results"]["teacher_ground_truth"] = _summary(oracle_closed, teacher_grid)
    print(f"[slope {args_cli.slope}] teacher: {json.dumps(report['results']['teacher_ground_truth'])}", flush=True)

    for spec in args_cli.oracle_perturb:
        mode, magnitude = spec.split(":")
        closed = evaluate_estimator_closed_loop(
            env, base_adapter, teacher_agent, _PerturbedOracle(base_adapter, mode, float(magnitude)), "LSTM", 1,
            args_cli.eval_episodes, args_cli.max_episode_steps, args_cli.seed,
        )
        report["results"][f"oracle_{mode}_{magnitude}"] = _summary(closed, {})
        print(f"[slope {args_cli.slope}] oracle {spec}: {json.dumps(report['results'][f'oracle_{mode}_{magnitude}'])}", flush=True)

    for path in ([] if args_cli.oracle_only else args_cli.estimator_checkpoints):
        estimator, payload = load_estimator(path, args_cli.device)
        adapter = make_policy_adapter("ppo_walk", env, payload["joint_preset"], **adapter_input_options(payload))
        estimator_type = payload["model_config"]["type"]
        window = payload["window"]
        closed = evaluate_estimator_closed_loop(
            env, adapter, teacher_agent, estimator, estimator_type, window,
            args_cli.eval_episodes, args_cli.max_episode_steps, args_cli.seed,
            failure_window=args_cli.failure_window,
        )
        grid = {} if args_cli.no_grid else evaluate_locomotion_grid(
            env, adapter, teacher_agent, estimator, estimator_type, window,
            settle_s=args_cli.grid_settle_s, measure_s=args_cli.grid_measure_s, seed=args_cli.seed,
        )
        name = Path(path).parent.name
        if name == "estimators" or Path(path).name != "best_estimator.pt":
            name = f"{Path(path).parent.name}/{Path(path).stem}"
        for groups in args_cli.swap_true:
            swapped = evaluate_estimator_closed_loop(
                env, adapter, teacher_agent, _ChannelSwap(estimator, adapter, groups), estimator_type, window,
                args_cli.eval_episodes, args_cli.max_episode_steps, args_cli.seed,
                failure_window=args_cli.failure_window,
            )
            report["results"][f"{name}+true_{groups}"] = _summary(swapped, {})
            print(f"[slope {args_cli.slope}] {name}+true_{groups}: {json.dumps(report['results'][f'{name}+true_{groups}'])}", flush=True)
        report["results"][name] = {"checkpoint": str(Path(path).resolve()), **adapter.input_config(), **_summary(closed, grid)}
        print(f"[slope {args_cli.slope}] {name}: {json.dumps(report['results'][name])}", flush=True)

    output = Path(args_cli.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {output}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
