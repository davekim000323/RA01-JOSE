"""DAgger student mode for the distillation baseline (RSS 2027 matched-budget cell).

The same network, inputs, history, DAgger schedule and data budget as the JOSE
estimator, but the network outputs the action directly and is regressed on the
frozen teacher's action at the true state. Only the adapter is changed, so every
rollout, evaluation and logging path of train_state_estimator.py is shared with
the estimator runs it is compared against.

* ``inject_estimate`` returns a tagged copy of the observation and ``action``
  returns the network output when it receives that copy. Untagged observations
  (the DAgger labels and the teacher reference) still go through the teacher.
* ``estimator_target`` returns an action-sized tensor whose first six columns are
  the true base velocities, so the step metrics that read them keep working. The
  training script swaps the dataset targets for the stored teacher actions.
"""

from __future__ import annotations

import types

import torch

_VEL_NAMES = tuple(f"base_lin_vel_{a}" for a in "xyz") + tuple(f"base_ang_vel_{a}" for a in "xyz")


class StudentSchema:
    def __init__(self, base):
        self._base = base

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def estimator_target_dim(self) -> int:
        return self._base.action_dim

    @property
    def estimator_target_names(self) -> tuple[str, ...]:
        return _VEL_NAMES + tuple(f"action_{i}" for i in range(self._base.action_dim - len(_VEL_NAMES)))


def make_student(adapter):
    base_schema = adapter.schema
    base_names = tuple(base_schema.estimator_target_names)
    vel_ids = [base_names.index(n) for n in _VEL_NAMES]
    core_env = adapter.core_env
    base_action = adapter.action
    tag: dict = {}

    def estimator_target(self):
        true = core_env.get_estimator_target()
        if true.shape[-1] != len(base_names):
            raise RuntimeError(f"Expected base target dim {len(base_names)}, got {true.shape[-1]}")
        out = torch.zeros((true.shape[0], base_schema.action_dim), device=true.device, dtype=true.dtype)
        out[:, : len(_VEL_NAMES)] = true[:, vel_ids]
        return out

    def inject_estimate(self, observations, estimate):
        if estimate.shape[-1] != base_schema.action_dim:
            raise ValueError("Student output does not match the action dimension")
        marker = observations.clone()
        tag["obs"], tag["act"] = marker, estimate
        return marker

    def action(self, agent, observations):
        if observations is tag.get("obs"):
            return tag["act"]
        return base_action(agent, observations)

    adapter.schema = StudentSchema(base_schema)
    adapter.estimator_target = types.MethodType(estimator_target, adapter)
    adapter.inject_estimate = types.MethodType(inject_estimate, adapter)
    adapter.action = types.MethodType(action, adapter)
    adapter.is_student = True
    return adapter


def use_teacher_actions(dataset):
    """Regress on the teacher's action at the true state (the DAgger label)."""
    dataset.targets = dataset.teacher_actions
    return dataset
