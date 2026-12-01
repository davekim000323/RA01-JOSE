"""Teacher and JOSE loaders that need only torch and numpy.

Importing the ``jose`` package registers Isaac Lab tasks, which a robot computer
does not have. This module therefore loads ``estimator/models.py`` by file path
and rebuilds the rsl-rl actor from the checkpoint tensors.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .g1_spec import REPO_ROOT, SDK_JOINT_NAMES

_spec = importlib.util.spec_from_file_location("_jose_models", REPO_ROOT / "estimator" / "models.py")
_models = importlib.util.module_from_spec(_spec)
import sys as _sys
_sys.modules["_jose_models"] = _models
_spec.loader.exec_module(_models)
build_estimator = _models.build_estimator

ESTIMATOR_SCHEMA_VERSION = 2  # schema.SCHEMA_VERSION


class TeacherPolicy:
    """Deterministic rsl-rl actor, 495 -> 29, ELU MLP.

    Accepts either a TorchScript export (``policy.pt`` from Isaac Lab's play
    script, normalizer included) or a raw ``model_*.pt`` training checkpoint. For
    the raw checkpoint the actor's Linear layers are read in index order, which is
    how rsl-rl's ``ActorCritic`` builds ``self.actor``. The walk agent config has
    ``empirical_normalization = False``, so there is no observation normalizer to
    restore. A checkpoint that carries one is refused rather than silently ignored.
    """

    def __init__(self, path: str | Path, device: str = "cpu"):
        path = Path(path)
        self.device = device
        self.kind = None
        try:
            self.net = torch.jit.load(str(path), map_location=device)
            self.kind = "jit"
        except Exception:
            ckpt = torch.load(path, map_location=device, weights_only=False)
            sd = ckpt.get("model_state_dict", ckpt)
            if any("normalizer" in k for k in sd) and any(
                k.startswith("actor_obs_normalizer") and "count" in k for k in sd
            ):
                count = [v for k, v in sd.items() if k.startswith("actor_obs_normalizer") and "count" in k][0]
                if float(count) > 1:
                    raise ValueError("checkpoint has a trained observation normalizer, export it as TorchScript")
            prefix = "actor." if any(k.startswith("actor.") for k in sd) else "actor.mlp."
            idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith("weight")})
            layers: list[nn.Module] = []
            for n, i in enumerate(idx):
                w, b = sd[f"{prefix}{i}.weight"], sd[f"{prefix}{i}.bias"]
                lin = nn.Linear(w.shape[1], w.shape[0])
                lin.weight.data.copy_(w); lin.bias.data.copy_(b)
                layers.append(lin)
                if n < len(idx) - 1:
                    layers.append(nn.ELU())
            self.net = nn.Sequential(*layers).to(device).eval()
            self.kind = "rsl_rl_checkpoint"
        self.in_dim = self._probe_in_dim()

    def _probe_in_dim(self) -> int | None:
        for m in getattr(self.net, "modules", lambda: [])():
            if isinstance(m, nn.Linear):
                return m.in_features
        return None

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        return self.net(x).reshape(-1).cpu().numpy().astype(np.float64)


class RandomTeacher:
    """Stand-in for pipeline tests when no teacher checkpoint is on this machine.

    Returns zero actions, so the PD targets stay at the default pose. A dry run
    with it checks timing, ordering, logging and the watchdog, not walking.
    """

    kind = "zero_action_stub"
    in_dim = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(29)


class JoseEstimator:
    """Streaming JOSE estimator with the training-time input contract.

    Input per policy step, in SDK joint order. Joint positions (absolute, rad),
    joint velocities (rad/s), then optional IMU (gyro, projected gravity), torque
    divided by the effort limit, and the last action, appended in that order
    (``estimator/adapters.py``). The window is zero-filled at start, as
    ``HistoryBuffer`` is after a reset, so the first ``window`` steps are a
    warm-up the watchdog does not trust.

    Output, the 9-D target ``(base_lin_vel_b, base_ang_vel_b, projected_gravity_b)``
    in raw units.
    """

    def __init__(self, path: str | Path, device: str = "cpu"):
        payload = torch.load(path, map_location=device, weights_only=True)
        if payload.get("jose_schema_version") != ESTIMATOR_SCHEMA_VERSION:
            raise ValueError("unsupported JOSE checkpoint schema")
        if payload.get("kind") != "estimator":
            raise ValueError("checkpoint is not a JOSE state estimator")
        names = tuple(payload.get("joint_names", SDK_JOINT_NAMES))
        if payload.get("joint_preset", "all") != "all" or names != SDK_JOINT_NAMES:
            raise ValueError("deploy supports the 29-joint 'all' preset only")
        cfg = payload["model_config"]
        self.window = int(cfg.get("window", payload.get("window", 50)))
        self.model = build_estimator(
            cfg["type"], cfg["input_dim"], cfg["output_dim"], cfg.get("hidden_size", 256),
            cfg.get("num_layers", 2), tuple(cfg.get("channels", (64, 128, 128))), self.window,
        ).to(device)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()
        self.device = device
        self.use_imu = bool(payload.get("imu_input", False))
        self.use_torque = bool(payload.get("torque_input", False))
        self.use_action = bool(payload.get("action_input", False))
        self.input_dim = int(cfg["input_dim"])
        self.output_dim = int(cfg["output_dim"])
        expect = 58 + 6 * self.use_imu + 29 * self.use_torque + 29 * self.use_action
        if expect != self.input_dim:
            raise ValueError(f"input width {self.input_dim} does not match the flags ({expect})")
        self.buf = np.zeros((self.window, self.input_dim), dtype=np.float32)
        self.steps = 0
        self.meta = {k: payload.get(k) for k in ("task", "adapter", "imu_input", "torque_input",
                                                  "torque_source", "torque_noise", "action_input", "window")}

    def reset(self) -> None:
        self.buf[:] = 0.0
        self.steps = 0

    @property
    def warm(self) -> bool:
        return self.steps >= self.window

    @torch.no_grad()
    def step(self, q_sdk, dq_sdk, gyro=None, grav=None, tau_norm_sdk=None, last_action_policy=None) -> np.ndarray:
        parts = [q_sdk, dq_sdk]
        if self.use_imu:
            parts += [gyro, grav]
        if self.use_torque:
            parts.append(tau_norm_sdk)
        if self.use_action:
            # adapters.py appends action_manager.action, which is in policy order
            parts.append(last_action_policy)
        frame = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts])
        self.buf = np.roll(self.buf, -1, axis=0)
        self.buf[-1] = frame
        self.steps += 1
        x = torch.as_tensor(self.buf, device=self.device).unsqueeze(0)
        return self.model.predict(x).reshape(-1).cpu().numpy().astype(np.float64)


def save_random_jose(path: str | Path, window: int = 50, torque: bool = False, seed: int = 0) -> None:
    """Write an untrained LSTM checkpoint in the real format, for dry runs only."""
    torch.manual_seed(seed)
    in_dim = 58 + 29 * torque
    m = build_estimator("LSTM", in_dim, 9, 64, 1)
    payload = {
        "jose_schema_version": ESTIMATOR_SCHEMA_VERSION, "kind": "estimator", "task": "dry_run",
        "adapter": "ppo_walk", "joint_preset": "all", "joint_names": SDK_JOINT_NAMES,
        "imu_input": False, "torque_input": torque, "torque_source": "pd", "torque_noise": None,
        "action_input": False, "velocity_source": "sim_joint_velocity", "window": window,
        "model_config": {**m.config(), "window": window}, "model_state_dict": m.state_dict(), "metrics": {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
