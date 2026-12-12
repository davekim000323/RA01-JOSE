"""Collection, supervised training, DAgger, evaluation, and checkpoint I/O."""

from __future__ import annotations

import copy
from contextlib import contextmanager
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import numpy as np
from torch import nn

from jose.distillation.command_eval import reset_ids

from ..schema import JOINT_PRESETS, SCHEMA_VERSION
from ..skrl_compat import force_skrl_isaaclab_reset, require_skrl_2
from .adapters import PolicyAdapter
from .metrics import MetricAccumulator, step_metrics
from .models import NormalizedEstimator, build_estimator


@contextmanager
def frozen_rng():
    """Run a block without advancing the random stream.

    skrl's Gaussian policy samples from its distribution on every ``act()`` call
    and discards the sample when the caller wants the mean, so evaluating the
    policy one extra time purely to *measure* something would still shift every
    later draw -- changing the very trajectory being measured, and every DAgger
    round after it. Metric-only work goes inside this so adding a metric can
    never alter a result.
    """
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


@dataclass
class RolloutDataset:
    histories: torch.Tensor
    targets: torch.Tensor
    frames: torch.Tensor
    teacher_actions: torch.Tensor
    # The teacher's true policy observation per sample, kept only for the
    # action-consistency loss (``--action-loss-weight``). None otherwise.
    policy_obs: torch.Tensor | None = None

    def _fields(self, other: "RolloutDataset") -> list[str]:
        fields = [name for name in self.__dataclass_fields__ if name != "policy_obs"]
        if self.policy_obs is not None and other.policy_obs is not None:
            fields.append("policy_obs")
        return fields

    def append(self, other: "RolloutDataset", max_size: int | None = None) -> "RolloutDataset":
        self_size = len(self.histories)
        other_size = len(other.histories)
        total_size = self_size + other_size
        if max_size is None or total_size <= max_size:
            return RolloutDataset(
                **{field: torch.cat((getattr(self, field), getattr(other, field))) for field in self._fields(other)}
            )

        # Do not concatenate the complete datasets before truncating. For a
        # 500k-sample w100 history, the old batch, new batch, concatenation and
        # indexed result would otherwise coexist and exceed 64 GB of RAM.
        device = self.histories.device
        selected = torch.randperm(total_size, device=device)[:max_size]
        values = {}
        copy_chunk = 4096
        for field in self._fields(other):
            first = getattr(self, field)
            second = getattr(other, field)
            if first.shape[1:] != second.shape[1:]:
                raise ValueError(f"Cannot append incompatible dataset field {field}")
            output = torch.empty((max_size, *first.shape[1:]), dtype=first.dtype, device=first.device)
            for start in range(0, max_size, copy_chunk):
                stop = min(start + copy_chunk, max_size)
                source = selected[start:stop]
                from_first = source < self_size
                if from_first.any():
                    destination = torch.arange(start, stop, device=device)[from_first]
                    output.index_copy_(0, destination, first.index_select(0, source[from_first]))
                if (~from_first).any():
                    destination = torch.arange(start, stop, device=device)[~from_first]
                    output.index_copy_(0, destination, second.index_select(0, source[~from_first] - self_size))
            values[field] = output
        return RolloutDataset(**values)

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.pid{os.getpid()}.tmp")
        try:
            data = {k: v for k, v in self.__dict__.items() if v is not None}
            torch.save({"dataset": data, "metadata": metadata or {}}, temporary)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def load(cls, path: str | Path) -> "RolloutDataset":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return cls(**payload["dataset"])

    @classmethod
    def load_with_metadata(cls, path: str | Path) -> tuple["RolloutDataset", dict]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return cls(**payload["dataset"]), payload.get("metadata", {})

    def project_joint_history(
        self,
        joint_ids: tuple[int, ...] | list[int],
        source_window: int,
        target_window: int,
        full_joint_count: int,
    ) -> "RolloutDataset":
        """Derive a shorter/subset estimator dataset without recollection.

        The source is expected to contain all joint positions followed by all
        joint velocities. Taking the newest history suffix is exactly
        equivalent to collecting with a shorter history buffer.
        """
        if target_window > source_window:
            raise ValueError(f"Cannot derive window {target_window} from cached window {source_window}")
        joint_ids = tuple(joint_ids)
        all_joints = joint_ids == tuple(range(full_joint_count))
        if target_window == source_window and all_joints:
            return self
        ids = list(joint_ids) + [full_joint_count + index for index in joint_ids]
        histories = self.histories[:, -target_window:]
        if not all_joints:
            histories = histories[:, :, ids]
            frames = self.frames[:, ids]
        else:
            # Clone a shorter suffix so deleting the source releases the much
            # larger backing storage of the longest-window cache.
            histories = histories.clone()
            frames = self.frames
        return RolloutDataset(
            histories=histories,
            targets=self.targets,
            frames=frames,
            teacher_actions=self.teacher_actions,
            policy_obs=self.policy_obs,
        )


def gravity_tilt_error_deg(estimate: torch.Tensor, target: torch.Tensor, schema) -> torch.Tensor | None:
    """Angle in degrees between estimated and true projected gravity, per sample.

    This is the roll-pitch error the teacher reads, independent of the vector's
    norm. Returns None for schemas without a projected-gravity target.
    """
    names = tuple(getattr(schema, "estimator_target_names", ()))
    wanted = ("projected_gravity_x", "projected_gravity_y", "projected_gravity_z")
    if not all(name in names for name in wanted):
        return None
    ids = torch.as_tensor([names.index(name) for name in wanted], device=estimate.device)
    predicted = torch.nn.functional.normalize(estimate.index_select(-1, ids), dim=-1)
    true = torch.nn.functional.normalize(target.index_select(-1, ids), dim=-1)
    cosine = (predicted * true).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine))


class _FailureTrace:
    """Ring buffer of per-env tilt and velocity error for the failure analysis."""

    def __init__(self, num_envs: int, window: int, schema, device):
        names = tuple(schema.estimator_target_names)
        self.lin = [names.index(f"base_lin_vel_{a}") for a in "xy"]
        self.ang = [names.index(f"base_ang_vel_{a}") for a in "xyz"]
        self.window = window
        self.buf = torch.zeros((num_envs, window, 3), device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.all_sum = torch.zeros(3, dtype=torch.float64)
        self.all_n = 0
        self.rows = {"death": [], "survive": []}
        self.death_steps: list[float] = []
        # Raw per-episode context one window before the end: true projected
        # gravity x/y (the local slope direction in the body frame while the
        # robot is upright), the velocity command and the episode step.
        self.grav = [names.index(f"projected_gravity_{a}") for a in "xy"]
        self.ctx = torch.zeros((num_envs, window, 5), device=device)
        self.contexts = {"death": [], "survive": []}

    def push(self, estimate, target, tilt, command=None):
        ctx = target[:, self.grav]
        if command is not None:
            ctx = torch.cat((ctx, command[:, :3]), dim=-1)
        else:
            ctx = torch.cat((ctx, torch.zeros_like(target[:, :3])), dim=-1)
        self.ctx = torch.roll(self.ctx, -1, dims=1)
        self.ctx[:, -1] = ctx
        error = estimate - target
        lin = error[:, self.lin].norm(dim=-1)
        ang = error[:, self.ang].norm(dim=-1)
        tilt = torch.zeros_like(lin) if tilt is None else tilt
        row = torch.stack((tilt, lin, ang), dim=-1)
        self.buf = torch.roll(self.buf, -1, dims=1)
        self.buf[:, -1] = row
        self.count += 1
        self.all_sum += row.double().sum(dim=0).cpu()
        self.all_n += row.shape[0]

    def record(self, ids, died, lengths):
        for env_id, dead, length in zip(ids.tolist(), died.tolist(), lengths.tolist()):
            # The last fifth of the window is left out, so the error that the
            # fall itself causes does not count as the error that caused it.
            n = int(min(self.count[env_id], self.window))
            skip = self.window // 5
            if n <= skip:
                continue
            seg = self.buf[env_id, -n:self.window - skip]
            stats = torch.cat((seg.mean(dim=0), seg.max(dim=0).values)).cpu().tolist()
            label = "death" if dead else "survive"
            self.rows[label].append(stats)
            self.contexts[label].append(self.ctx[env_id, -n].cpu().tolist() + seg[:, 0].cpu().tolist()[:1] + [float(length)])
            if dead:
                self.death_steps.append(float(length))

    def reset(self, ids):
        self.count[ids] = 0
        self.buf[ids] = 0.0
        self.ctx[ids] = 0.0

    def summary(self) -> dict:
        keys = ("tilt_deg", "lin_xy", "ang")
        out = {f"all_mean_{k}": float(v) for k, v in zip(keys, (self.all_sum / max(self.all_n, 1)).tolist())}
        for label, rows in self.rows.items():
            if not rows:
                continue
            arr = np.asarray(rows)
            for i, k in enumerate(keys):
                out[f"{label}_last{self.window}_mean_{k}"] = float(arr[:, i].mean())
                out[f"{label}_last{self.window}_peak_{k}"] = float(arr[:, 3 + i].mean())
        out["failure_contexts"] = {
            "columns": ["true_grav_x", "true_grav_y", "cmd_vx", "cmd_vy", "cmd_wz", "tilt_err_deg_at_start", "episode_step"],
            **self.contexts,
        }
        if self.death_steps:
            steps = np.asarray(self.death_steps)
            out["death_step_quartiles"] = [float(q) for q in np.percentile(steps, (25, 50, 75))]
        return out


class HistoryBuffer:
    def __init__(self, num_envs: int, window: int, input_dim: int, device: torch.device | str):
        self.values = torch.zeros((num_envs, window, input_dim), device=device)

    def push(self, frame: torch.Tensor) -> torch.Tensor:
        self.values = torch.roll(self.values, -1, dims=1)
        self.values[:, -1] = frame
        return self.values

    def reset(self, done: torch.Tensor) -> None:
        self.values[done] = 0.0


def gt_warmup_steps() -> int:
    """Ground-truth warm-up length (the original JOSE recipe), opt-in.

    With ``JOSE_GT_WARMUP=W`` (e.g. 25, the window length) the teacher acts on the
    true state for the first ``W`` steps of every episode while the zero-filled
    history fills, both in DAgger rollouts and in closed-loop evaluation. The
    default 0 keeps the previous behaviour (estimate used from step 0).
    """
    return max(0, int(os.environ.get("JOSE_GT_WARMUP", "0") or 0))


def warmup_action(adapter, teacher_agent, observations, estimate, target, live):
    """Action with the ground-truth warm-up applied to environments not yet live.

    For the JOSE estimator the true state is injected; for the student baseline
    (whose output is the action itself) the teacher acts on the true observation.
    """
    if getattr(adapter, "is_student", False):
        student = adapter.action(teacher_agent, adapter.inject_estimate(observations, estimate))
        teacher = adapter.action(teacher_agent, observations)
        return torch.where(live[:, None], student, teacher)
    mixed = torch.where(live[:, None], estimate, target)
    return adapter.action(teacher_agent, adapter.inject_estimate(observations, mixed))


@torch.no_grad()
def collect_rollout(
    env,
    adapter: PolicyAdapter,
    teacher_agent,
    steps: int,
    window: int = 50,
    estimator: NormalizedEstimator | None = None,
    estimator_ratio: float = 0.0,
    action_noise: float = 0.0,
    max_samples: int | None = None,
    store_policy_obs: bool = False,
) -> tuple[RolloutDataset, dict]:
    force_skrl_isaaclab_reset(env)
    observations, _ = env.reset()
    history = HistoryBuffer(observations.shape[0], window, adapter.input_dim, observations.device)
    histories, targets, frames, teacher_actions = [], [], [], []
    policy_obs: list[torch.Tensor] = []
    deaths = timeouts = 0
    returns = torch.zeros(observations.shape[0], device=observations.device)
    lengths = torch.zeros(observations.shape[0], device=observations.device)
    completed_returns: list[float] = []
    completed_lengths: list[float] = []
    metrics = MetricAccumulator()
    previous_action = torch.zeros((observations.shape[0], adapter.schema.action_dim), device=observations.device)

    if estimator is not None:
        estimator.eval()
    teacher_agent.enable_training_mode(False, apply_to_models=True)
    warmup = gt_warmup_steps()
    samples_per_step = observations.shape[0]
    if max_samples is not None:
        samples_per_step = max(1, min(observations.shape[0], max_samples // max(steps, 1)))
    for _ in range(steps):
        frame = adapter.estimator_input()
        target = adapter.estimator_target()
        sequence = history.push(frame)
        teacher_action = adapter.action(teacher_agent, observations)
        action = teacher_action
        estimator_action = None
        if estimator is not None and estimator_ratio > 0.0:
            estimate = estimator.predict(frame if estimator.__class__.__name__.startswith("MLP") else sequence)
            use_estimator = torch.rand(observations.shape[0], device=observations.device) < estimator_ratio
            if warmup:
                use_estimator = use_estimator & (lengths >= warmup)
            estimated_obs = adapter.inject_estimate(observations, estimate)
            estimator_action = adapter.action(teacher_agent, estimated_obs)
            action = torch.where(use_estimator[:, None], estimator_action, teacher_action)
        if action_noise:
            action = action + action_noise * torch.randn_like(action)
        if samples_per_step < observations.shape[0]:
            sample_ids = torch.randperm(observations.shape[0], device=observations.device)[:samples_per_step]
        else:
            sample_ids = slice(None)
        histories.append(sequence[sample_ids].cpu().clone())
        targets.append(target[sample_ids].cpu().clone())
        frames.append(frame[sample_ids].cpu().clone())
        teacher_actions.append(teacher_action[sample_ids].cpu().clone())
        if store_policy_obs:
            policy_obs.append(observations[sample_ids].cpu().clone())
        observations, rewards, terminated, truncated, _ = env.step(action)
        returns += rewards.flatten()
        lengths += 1
        metrics.add(
            step_metrics(
                adapter.core_env, adapter, teacher_agent,
                action=action, previous_action=previous_action, rewards=rewards,
                policy_action=estimator_action, teacher_action=teacher_action,
            )
        )
        previous_action = action
        done = (terminated | truncated).flatten()
        deaths += int(terminated.sum())
        timeouts += int((truncated & ~terminated).sum())
        if done.any():
            completed_returns.extend(returns[done].cpu().tolist())
            completed_lengths.extend(lengths[done].cpu().tolist())
            returns[done] = 0.0
            lengths[done] = 0.0
            history.reset(done)
            previous_action[done] = 0.0
            # Re-draw the IMU fault for the environments that just reset. The
            # model in distillation/imu.py holds a per-episode gyro bias and a
            # latency ring; carrying them across a reset would hand the estimator
            # one fixed offset for the whole run instead of a fresh one each
            # episode, which is a far easier problem than deployment.
            # `getattr` because only the randomized JOSE+IMU arm carries one.
            imu_corruptor = getattr(adapter, "imu_corruptor", None)
            if imu_corruptor is not None:
                imu_corruptor.reset(reset_ids(done))

    dataset = RolloutDataset(
        *(torch.cat(items) for items in (histories, targets, frames, teacher_actions)),
        policy_obs=torch.cat(policy_obs) if store_policy_obs else None,
    )
    stats = {
        "samples": len(dataset.targets),
        "deaths": deaths,
        "timeouts": timeouts,
        "death_rate": 100.0 * deaths / (deaths + timeouts) if deaths + timeouts else 0.0,
        "timeout_rate": 100.0 * timeouts / (deaths + timeouts) if deaths + timeouts else 0.0,
        "return_mean": sum(completed_returns) / len(completed_returns) if completed_returns else 0.0,
        "episode_length_mean": sum(completed_lengths) / len(completed_lengths) if completed_lengths else 0.0,
        "episode_length_std": float(np.std(completed_lengths)) if completed_lengths else 0.0,
        "success_rate": 100.0 * timeouts / (deaths + timeouts) if deaths + timeouts else 0.0,
        "velocity_source": "sim_joint_velocity",
        **metrics.mean(),
    }
    return dataset, stats


@torch.no_grad()
def evaluate_estimator_closed_loop(
    env,
    adapter: PolicyAdapter,
    teacher_agent,
    estimator: NormalizedEstimator,
    estimator_type: str,
    window: int,
    episodes: int = 200,
    max_episode_steps: int = 1000,
    seed: int | None = None,
    failure_window: int = 0,
) -> dict:
    """Evaluate estimator-injected teacher observations over completed episodes.

    With ``failure_window`` > 0 it also reports the estimate error over the last
    ``failure_window`` steps before each death, next to the error over all steps,
    so a failure can be traced to the channel that was wrong when it happened.
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    force_skrl_isaaclab_reset(env)
    observations, _ = env.reset()
    history = HistoryBuffer(observations.shape[0], window, adapter.input_dim, observations.device)
    returns = torch.zeros(observations.shape[0], device=observations.device)
    lengths = torch.zeros_like(returns)
    completed_returns: list[float] = []
    completed_lengths: list[float] = []
    deaths = timeouts = 0
    squared_error = torch.zeros(adapter.schema.estimator_target_dim, dtype=torch.float64)
    sample_count = 0
    tilt_error_sum = 0.0
    tilt_error_sq_sum = 0.0
    estimator.eval()
    teacher_agent.enable_training_mode(False, apply_to_models=True)
    # Same fidelity metrics every other method reports, so the estimator is not
    # a row of blanks in the comparison table. Every added call sits inside
    # frozen_rng(), which is what keeps the rollout -- and therefore every later
    # DAgger round -- bit-identical to runs made before these metrics existed.
    metrics = MetricAccumulator()
    previous_action = torch.zeros((observations.shape[0], adapter.schema.action_dim), device=observations.device)
    failure = _FailureTrace(observations.shape[0], failure_window, adapter.schema, observations.device) if failure_window > 0 else None
    warmup = gt_warmup_steps()
    max_steps = max_episode_steps * max(1, (episodes + observations.shape[0] - 1) // observations.shape[0] + 1)
    for _ in range(max_steps):
        frame = adapter.estimator_input()
        target = adapter.estimator_target()
        sequence = history.push(frame)
        model_input = frame if estimator_type.upper() == "MLP" else sequence
        estimate = estimator.predict(model_input)
        if warmup:
            # Error statistics over post-warm-up steps only; during warm-up the
            # teacher is driven by the true state.
            live = lengths >= warmup
            squared_error += ((estimate - target)[live]).double().square().sum(dim=0).cpu()
            sample_count += int(live.sum())
            tilt = gravity_tilt_error_deg(estimate, target, adapter.schema)
            if tilt is not None:
                tilt_error_sum += float(tilt[live].double().sum())
                tilt_error_sq_sum += float(tilt[live].double().square().sum())
        else:
            squared_error += (estimate - target).double().square().sum(dim=0).cpu()
            sample_count += target.shape[0]
            tilt = gravity_tilt_error_deg(estimate, target, adapter.schema)
            if tilt is not None:
                tilt_error_sum += float(tilt.double().sum())
                tilt_error_sq_sum += float(tilt.double().square().sum())
        if failure is not None:
            command_term = getattr(getattr(adapter.core_env, "command_manager", None), "get_command", None)
            failure.push(estimate, target, tilt, command_term("base_velocity") if command_term else None)
        if warmup:
            action = warmup_action(adapter, teacher_agent, observations, estimate, target, lengths >= warmup)
        else:
            action = adapter.action(teacher_agent, adapter.inject_estimate(observations, estimate))
        driving_observations = observations
        observations, rewards, terminated, truncated, _ = env.step(action)
        returns += rewards.flatten()
        lengths += 1
        with frozen_rng():
            # The same teacher, driven by the true state instead of the
            # estimate: the gap between the two is exactly this method's
            # imitation error, and is the quantity collect_rollout already
            # reports for the students.
            teacher_action = adapter.action(teacher_agent, driving_observations)
            metrics.add(
                step_metrics(
                    adapter.core_env, adapter, teacher_agent,
                    action=action, previous_action=previous_action, rewards=rewards,
                    policy_action=action, teacher_action=teacher_action,
                )
            )
        previous_action = action
        done = (terminated | truncated).flatten()
        if done.any():
            done_ids = done.nonzero(as_tuple=False).squeeze(-1)
            remaining = episodes - len(completed_lengths)
            selected = done_ids[:remaining]
            completed_returns.extend(returns[selected].cpu().tolist())
            completed_lengths.extend(lengths[selected].cpu().tolist())
            deaths += int(terminated[selected].sum())
            if failure is not None:
                failure.record(selected, terminated.flatten()[selected], lengths[selected])
                failure.reset(done_ids)
            timeouts += int((truncated[selected] & ~terminated[selected]).sum())
            returns[done_ids] = 0.0
            lengths[done_ids] = 0.0
            history.reset(done)
            previous_action[done] = 0.0
            imu_corruptor = getattr(adapter, "imu_corruptor", None)
            if imu_corruptor is not None:
                imu_corruptor.reset(reset_ids(done))
            if len(completed_lengths) >= episodes:
                break
    if not completed_lengths:
        raise RuntimeError("Closed-loop evaluation completed no episodes")
    target_rmse = (squared_error / max(sample_count, 1)).sqrt().float()
    return {
        "episodes": len(completed_lengths),
        "episode_length_mean": sum(completed_lengths) / len(completed_lengths),
        "episode_length_std": float(np.std(completed_lengths)),
        "return_mean": sum(completed_returns) / len(completed_returns),
        "deaths": deaths,
        "timeouts": timeouts,
        "death_rate": 100.0 * deaths / len(completed_lengths),
        "timeout_rate": 100.0 * timeouts / len(completed_lengths),
        "success_rate": 100.0 * timeouts / len(completed_lengths),
        "rmse": float(target_rmse.square().mean().sqrt()),
        "target_rmse": target_rmse.tolist(),
        "tilt_error_deg_mean": tilt_error_sum / max(sample_count, 1),
        "tilt_error_deg_rmse": (tilt_error_sq_sum / max(sample_count, 1)) ** 0.5,
        **(failure.summary() if failure is not None else {}),
        **metrics.mean(),
    }


def uses_locomotion_eval(adapter: PolicyAdapter) -> bool:
    """Whether this adapter's task is judged by command tracking.

    Dispatching on the adapter rather than the task id keeps the decision with
    the object that already knows the observation contract, so a new locomotion
    task inherits the right evaluation by choosing the right adapter.
    """
    return adapter.name() == "ppo_walk"


@torch.no_grad()
def evaluate_locomotion_grid(
    env,
    adapter: PolicyAdapter,
    teacher_agent,
    estimator: NormalizedEstimator | None,
    estimator_type: str,
    window: int,
    settle_s: float = 1.0,
    measure_s: float = 4.0,
    seed: int | None = None,
    with_sanity_checks: bool = False,
) -> dict:
    """Command-tracking evaluation for the locomotion task.

    The episode-based evaluation above is kept because it produces
    `episode_length_mean` and the survival columns, but on this task those pin to
    their ceilings for any competent teacher and separate nothing. This drives
    the same policy over a fixed command grid instead and reports how well it
    still follows each command -- with `estimator` set, through the estimate; with
    it None, from the true privileged state, which is the teacher baseline the
    report subtracts against.

    Estimator RMSE is accumulated in the same rollout, so it is measured under
    exactly the states the tracking numbers were measured under.
    """
    from .locomotion import CommandEvaluator, resolve_feet_cfgs, run_sanity_checks, summarize

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    unwrapped = adapter.core_env
    feet_sensor_cfg, feet_asset_cfg = resolve_feet_cfgs(unwrapped.scene)
    step_dt = unwrapped.step_dt
    evaluator = CommandEvaluator(
        env,
        feet_sensor_cfg,
        feet_asset_cfg,
        settle_steps=int(round(settle_s / step_dt)),
        measure_steps=int(round(measure_s / step_dt)),
    )

    history: HistoryBuffer | None = None
    squared_error = torch.zeros(adapter.schema.estimator_target_dim, dtype=torch.float64)
    sample_count = 0
    tilt_sums = [0.0, 0.0]

    if estimator is not None:
        estimator.eval()
    teacher_agent.enable_training_mode(False, apply_to_models=True)

    def act(observations):
        nonlocal history, squared_error, sample_count, tilt_sums
        if estimator is None:
            return adapter.action(teacher_agent, observations)
        if history is None:
            history = HistoryBuffer(observations.shape[0], window, adapter.input_dim, observations.device)
        frame = adapter.estimator_input()
        target = adapter.estimator_target()
        sequence = history.push(frame)
        model_input = frame if estimator_type.upper() == "MLP" else sequence
        estimate = estimator.predict(model_input)
        warmup = gt_warmup_steps()
        live = (unwrapped.episode_length_buf >= warmup) if warmup else torch.ones(target.shape[0], dtype=torch.bool, device=target.device)
        squared_error += ((estimate - target)[live]).double().square().sum(dim=0).cpu()
        sample_count += int(live.sum())
        tilt = gravity_tilt_error_deg(estimate, target, adapter.schema)
        if tilt is not None:
            tilt_sums[0] += float(tilt[live].double().sum())
            tilt_sums[1] += float(tilt[live].double().square().sum())
        if warmup:
            return warmup_action(adapter, teacher_agent, observations, estimate, target, live)
        return adapter.action(teacher_agent, adapter.inject_estimate(observations, estimate))

    def on_step(dones):
        if dones is not None and dones.any():
            if history is not None:
                history.reset(dones)
            imu_corruptor = getattr(adapter, "imu_corruptor", None)
            if imu_corruptor is not None:
                imu_corruptor.reset(reset_ids(dones))

    results = evaluator.run_all(act, on_step=on_step)
    metrics = summarize(results)
    if with_sanity_checks:
        # Run here rather than in the caller: the checks need the full per-command
        # records, which `summarize` deliberately trims down for the report.
        metrics["sanity_checks"] = [
            {"name": name, "passed": passed, "detail": detail}
            for name, passed, detail in run_sanity_checks(results)
        ]
    if estimator is not None and sample_count:
        target_rmse = (squared_error / sample_count).sqrt().float()
        metrics["grid_rmse"] = float(target_rmse.square().mean().sqrt())
        metrics["grid_target_rmse"] = target_rmse.tolist()
        metrics["grid_tilt_error_deg_mean"] = tilt_sums[0] / sample_count
        metrics["grid_tilt_error_deg_rmse"] = (tilt_sums[1] / sample_count) ** 0.5
    return metrics


@torch.no_grad()
def _record_body_trajectory(env, adapter, policy, *, seed: int, horizon: int, on_reset=None):
    """Roll `policy` for `horizon` steps from a seeded reset, logging body positions."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    force_skrl_isaaclab_reset(env)
    observations, _ = env.reset()
    if on_reset is not None:
        on_reset()
    bodies, roots = [], []
    for _ in range(horizon):
        bodies.append(adapter.body_positions().clone())
        roots.append(adapter.root_position().clone())
        observations, _, _, _, _ = env.step(policy(observations))
    return torch.stack(bodies), torch.stack(roots)


def evaluate_paired_motion_fidelity(
    env,
    adapter: PolicyAdapter,
    teacher_agent,
    policy,
    *,
    seed: int,
    horizon: int = 100,
    on_reset=None,
) -> dict:
    """Teacher-relative MPJPE: how far the student's motion drifts from the teacher's.

    Both policies are rolled from the same seeded reset, so step t of each
    rollout starts from the same initial condition, and the per-body position
    gap at step t is the motion difference the policies themselves caused.
    Reported in millimetres, following PHC / ExBody2 / OmniH2O.

    Two rollouts cannot share an env, so this runs them back to back. That
    consumes RNG, which is why callers must invoke it *after* training rather
    than between DAgger rounds -- the RNG state is saved and restored here so a
    caller that ignores that still cannot perturb its own training stream.

    Trajectories diverge chaotically once the policies differ at all, so
    `horizon` is deliberately bounded and reported alongside the numbers: an
    MPJPE without its horizon is meaningless.

    `on_reset` is invoked after each env reset, for policies carrying state of
    their own (a history buffer, a sensor corruptor) that must be cleared so the
    second rollout really does start where the first one did.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    try:
        teacher_bodies, teacher_roots = _record_body_trajectory(
            env, adapter, lambda obs: adapter.action(teacher_agent, obs),
            seed=seed, horizon=horizon, on_reset=on_reset,
        )
        student_bodies, student_roots = _record_body_trajectory(
            env, adapter, policy, seed=seed, horizon=horizon, on_reset=on_reset,
        )
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)

    millimetres = 1000.0
    global_error = (student_bodies - teacher_bodies).norm(dim=-1) * millimetres
    local_error = (
        (student_bodies - student_roots.unsqueeze(2)) - (teacher_bodies - teacher_roots.unsqueeze(2))
    ).norm(dim=-1) * millimetres
    root_error = (student_roots - teacher_roots).norm(dim=-1) * millimetres
    return {
        "mpjpe_g": float(global_error.mean()),
        "mpjpe_l": float(local_error.mean()),
        "root_position_error": float(root_error.mean()),
        "mpjpe_horizon": horizon,
        "mpjpe_per_body": {
            name: float(global_error[:, :, index].mean())
            for index, name in enumerate(adapter.body_names())
        },
        # Kept so the divergence curve can be plotted later without re-running.
        "mpjpe_by_step": [
            {
                "step": step,
                "mpjpe_g": float(global_error[step].mean()),
                "mpjpe_l": float(local_error[step].mean()),
                "root_position_error": float(root_error[step].mean()),
            }
            for step in range(horizon)
        ],
    }


def _fit_model(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str,
    epoch_callback: Callable[[dict], None] | None = None,
    seed: int = 0,
    target_weights: torch.Tensor | None = None,
    extra_loss: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict:
    model.to(device)
    weights = None if target_weights is None else target_weights.to(device).float()

    def loss_fn(prediction, target):
        if weights is None:
            return nn.functional.mse_loss(prediction, target)
        return ((prediction - target).square() * weights).sum(dim=-1).mean() / weights.sum()

    size = len(targets)
    validation_size = max(1, min(size // 10, 10000))
    # A local generator, not the global RNG. The split and the per-epoch shuffle
    # must depend only on `seed`, never on how much randomness was drawn before
    # this call -- otherwise a dataset cache *hit* (no rollout collection, so no
    # `torch.randperm` in `collect_rollout`) and a cache *miss* consume different
    # amounts of the global stream and fit different weights from identical data.
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(size, generator=generator)
    validation_ids, training_ids = order[:validation_size], order[validation_size:]
    if len(training_ids) == 0:
        raise ValueError("At least two samples are required for training")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1.0e-4)
    best_loss, best_state = float("inf"), None
    history = []
    gradient_steps = 0
    for epoch in range(epochs):
        model.train()
        permutation = training_ids[torch.randperm(len(training_ids), generator=generator)]
        train_total = 0.0
        extra_total = 0.0
        for start in range(0, len(permutation), batch_size):
            ids = permutation[start : start + batch_size]
            prediction = model(inputs[ids].to(device))
            loss = loss_fn(prediction, targets[ids].to(device))
            if extra_loss is not None:
                extra = extra_loss(prediction, ids, loss.detach())
                extra_total += float(extra) * len(ids)
                loss = loss + extra
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_total += float(loss) * len(ids)
            gradient_steps += 1
        model.eval()
        with torch.no_grad():
            validation_loss = float(
                loss_fn(model(inputs[validation_ids].to(device)), targets[validation_ids].to(device))
            )
        row = {"epoch": epoch + 1, "train_mse": train_total / len(training_ids), "validation_mse": validation_loss}
        if extra_loss is not None:
            row["train_action_loss"] = extra_total / len(training_ids)
        history.append(row)
        if epoch_callback is not None:
            epoch_callback(row)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        # Held-out residuals of the kept weights, in the fitted (normalized) target units.
        residuals = (model(inputs[validation_ids].to(device)) - targets[validation_ids].to(device)).float().cpu()
    return {
        "best_validation_mse": best_loss, "epochs": history, "gradient_steps": gradient_steps,
        "validation_channel_rmse": residuals.square().mean(dim=0).sqrt().tolist(),
        "_validation_residuals": residuals, "_validation_ids": validation_ids,
    }


def train_estimator(
    estimator: NormalizedEstimator,
    dataset: RolloutDataset,
    estimator_type: str,
    epochs: int = 50,
    batch_size: int = 1024,
    learning_rate: float = 1.0e-3,
    device: str = "cuda:0",
    epoch_callback: Callable[[dict], None] | None = None,
    seed: int = 0,
    target_weights: torch.Tensor | None = None,
    action_loss: "ActionConsistencyLoss | None" = None,
) -> dict:
    inputs = dataset.frames if estimator_type.upper() == "MLP" else dataset.histories
    estimator.to(inputs.device)
    if not getattr(estimator, "keep_normalization", False):
        # Warm-started estimators keep the loaded statistics so fine-tuning starts
        # from the same function instead of a re-normalized one.
        estimator.set_normalization(inputs, dataset.targets)
    normalized_targets = estimator.normalized_targets(dataset.targets)
    return _fit_model(
        estimator, inputs, normalized_targets, epochs, batch_size, learning_rate, device,
        epoch_callback, seed, target_weights,
        None if action_loss is None else action_loss.bind(estimator, dataset),
    )


class ActionConsistencyLoss:
    """Estimator loss measured through the frozen teacher.

    The state loss treats a 1 deg tilt error and a 0.02 m/s velocity error by
    their size in target units. The teacher does not: the channel-swap
    diagnostic shows its falls come almost entirely from tilt error. This term
    writes the estimate into the teacher's observation, runs the frozen teacher
    with gradients enabled, and penalises the change in its action against the
    same observation carrying the true state. Errors are therefore weighted by
    the teacher's own sensitivity, J^T J in the linearised view.

    Every history slot of the three estimated terms receives the same value
    (constant hold) for both the estimate and the truth, so the action
    difference comes from the estimate error alone.
    """

    def __init__(self, policy: Callable[[torch.Tensor], torch.Tensor], history_indices, scales, weight: float):
        self.policy = policy
        self.history_indices = torch.as_tensor(history_indices, dtype=torch.long)
        self.scales = torch.as_tensor(scales, dtype=torch.float32)
        self.weight = float(weight)
        # Set on the first batch so that weight 1 means the action term starts
        # equal in size to the state term, then kept fixed for the whole run.
        self.scale: float | None = None

    def _inject(self, observations: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        frames = len(self.history_indices) // state.shape[-1]
        values = (state * self.scales.to(state.device)).repeat(1, frames)
        result = observations.clone()
        result[:, self.history_indices.to(state.device)] = values
        return result

    def bind(self, estimator: NormalizedEstimator, dataset: "RolloutDataset"):
        if dataset.policy_obs is None:
            raise ValueError("The action-consistency loss needs a dataset collected with store_policy_obs=True")
        policy_obs, raw_targets = dataset.policy_obs, dataset.targets

        def loss(prediction: torch.Tensor, ids: torch.Tensor, state_loss: torch.Tensor) -> torch.Tensor:
            device = prediction.device
            estimate = prediction * estimator.output_std + estimator.output_mean
            observations = policy_obs[ids].to(device)
            truth = raw_targets[ids].to(device)
            with torch.no_grad():
                reference = self.policy(self._inject(observations, truth))
            action = self.policy(self._inject(observations, estimate))
            if not action.requires_grad:
                raise RuntimeError("The teacher policy returned no gradient; it must not run under no_grad")
            raw = nn.functional.mse_loss(action, reference)
            if self.scale is None:
                self.scale = float(state_loss) / max(float(raw.detach()), 1.0e-8)
                print(f"  action-consistency scale fixed at {self.scale:.4g} "
                      f"(state {float(state_loss):.4g}, action {float(raw.detach()):.4g})", flush=True)
            return self.weight * self.scale * raw

        return loss


def evaluate_predictions(
    estimator: NormalizedEstimator,
    dataset: RolloutDataset,
    estimator_type: str,
    device: str,
    target_names: tuple[str, ...] | list[str] | None = None,
) -> dict:
    inputs = dataset.frames if estimator_type.upper() == "MLP" else dataset.histories
    estimator.eval().to(device)
    start = time.perf_counter()
    with torch.no_grad():
        prediction = estimator.predict(inputs.to(device)).cpu()
    elapsed = time.perf_counter() - start
    error = prediction - dataset.targets
    mse = error.square().mean(dim=0)
    variance = dataset.targets.var(dim=0).clamp_min(1.0e-8)
    metrics = {
        "mae": float(error.abs().mean()),
        "rmse": float(error.square().mean().sqrt()),
        "r2": float((1.0 - mse / variance).mean()),
        "target_mae": error.abs().mean(dim=0).tolist(),
        "target_rmse": mse.sqrt().tolist(),
        "inference_ms_per_sample": elapsed * 1000.0 / len(inputs),
        "parameters": sum(parameter.numel() for parameter in estimator.parameters()),
        "trace_target": dataset.targets[:200].tolist(),
        "trace_prediction": prediction[:200].tolist(),
    }
    if target_names is not None:
        metrics["target_names"] = list(target_names)
    return metrics


def save_jose_checkpoint(
    path: str | Path,
    model: nn.Module,
    adapter: PolicyAdapter,
    task: str,
    window: int,
    metrics: dict,
    kind: str = "estimator",
) -> None:
    skrl_version = require_skrl_2()
    payload = {
        "jose_schema_version": SCHEMA_VERSION,
        "kind": kind,
        "skrl_version": skrl_version,
        "task": task,
        "adapter": adapter.name(),
        "observation_schema": adapter.schema.to_dict(),
        "joint_preset": adapter.joint_preset,
        "joint_names": JOINT_PRESETS[adapter.joint_preset],
        # What the estimator reads, so a loader can rebuild the adapter that
        # matches these weights instead of inferring it from the input width.
        # False for every checkpoint written before the JOSE+IMU arm existed;
        # `getattr` is what makes those still loadable.
        "imu_input": getattr(adapter, "use_imu", False),
        "torque_input": getattr(adapter, "use_torque", False),
        "torque_source": getattr(adapter, "torque_source", "pd"),
        "torque_noise": adapter.torque_noise.to_dict() if hasattr(adapter, "torque_noise") else None,
        "action_input": getattr(adapter, "use_action", False),
        "foot_normal_input": getattr(adapter, "use_foot_normal", False),
        "command_input": getattr(adapter, "use_command", False),
        "velocity_source": "sim_joint_velocity",
        "window": window,
        "model_config": model.config() if hasattr(model, "config") else {"type": model.__class__.__name__},
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
        "module_manifest": sorted(model.state_dict()),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    json_payload = {
        key: value for key, value in payload.items() if key not in ("model_state_dict", "module_manifest")
    }
    path.with_suffix(".json").write_text(
        json.dumps(json_payload, indent=2),
        encoding="utf-8",
    )


def load_estimator(path: str | Path, device: str = "cpu") -> tuple[NormalizedEstimator, dict]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("jose_schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported JOSE checkpoint schema")
    if payload.get("kind") != "estimator":
        raise ValueError("Checkpoint is not a JOSE state estimator")
    if payload.get("velocity_source") != "sim_joint_velocity":
        raise ValueError("Checkpoint was not trained with simulator joint velocities")
    config = payload["model_config"]
    estimator = build_estimator(
        config["type"], config["input_dim"], config["output_dim"],
        config.get("hidden_size", 256), config.get("num_layers", 2), tuple(config.get("channels", (64, 128, 128))),
        config.get("window", payload.get("window", 50)),
    ).to(device)
    estimator.load_state_dict(payload["model_state_dict"])
    estimator.eval()
    return estimator, payload


def adapter_input_options(payload: dict) -> dict:
    """Adapter keyword arguments that reproduce a checkpoint's estimator input.

    Checkpoints written before the torque arm lack these keys and resolve to the
    encoder-only configuration.
    """
    from .torque import TorqueNoiseCfg

    noise = payload.get("torque_noise") or {}
    return {
        "use_imu": bool(payload.get("imu_input", False)),
        "use_torque": bool(payload.get("torque_input", False)),
        "torque_source": payload.get("torque_source", "pd"),
        "torque_noise": TorqueNoiseCfg(**noise),
        "use_action": bool(payload.get("action_input", False)),
        "use_foot_normal": bool(payload.get("foot_normal_input", False)),
        "use_command": bool(payload.get("command_input", False)),
    }
