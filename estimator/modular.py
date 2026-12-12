"""Modular Embodiment-Agnostic JOSE Architecture & Unsupervised Body-Adapter Recalibration.

Decomposes JOSE into four swappable blocks:
  1. ``BodyAdapter`` (thin per-robot MLP, ~25k params): maps raw joint frame -> canonical latent_dim.
  2. ``SharedPhysicsCore`` (ONE 2-layer LSTM shared across embodiments): temporal physical observer.
  3. ``TeacherReadoutHead`` (thin per-teacher MLP): maps physics belief z_t -> privileged state s_t.
  4. ``NextJointPredictor`` (thin 2-layer MLP): predicts (q_{t+1}, dq_{t+1}) from (z_t, a_t) to enable
     unsupervised ~1-minute real-hardware recalibration of ``BodyAdapter`` with Core + Predictor frozen.
"""

from __future__ import annotations

import torch
from torch import nn

from .models import NormalizedEstimator


def _set_trainable(module: nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(flag)


class BodyAdapter(nn.Module):
    """Thin per-robot front-end encoder mapping raw joint frames into canonical physics space."""

    def __init__(self, input_dim: int, latent_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedPhysicsCore(nn.Module):
    """Embodiment-agnostic 2-layer LSTM temporal observer operating in canonical physics space."""

    def __init__(self, latent_dim: int = 128, hidden_size: int = 256, num_layers: int = 2):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(latent_dim, hidden_size, num_layers=num_layers, batch_first=True)

    def forward(self, seq_emb: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(seq_emb)
        return hidden[-1]


class TeacherReadoutHead(nn.Module):
    """Thin per-teacher readout head mapping physical belief z_t to privileged state s_t."""

    def __init__(self, hidden_size: int = 256, output_dim: int = 9):
        super().__init__()
        self.hidden_size = hidden_size
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class NextJointPredictor(nn.Module):
    """Lightweight 1-step forward predictor (z_t, a_t) -> (q_{t+1}, dq_{t+1}) for test-time calibration."""

    def __init__(self, hidden_size: int = 256, action_dim: int = 29, joint_dim: int = 58):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.joint_dim = joint_dim
        self.net = nn.Sequential(
            nn.Linear(hidden_size + action_dim, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, joint_dim),
        )

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((z, action), dim=-1))


class ModularJOSE(NormalizedEstimator):
    """Drop-in ``NormalizedEstimator`` implementing BodyAdapter + SharedPhysicsCore + Readout + NextJointPredictor.

    Compatible with existing ``train_state_estimator.py`` / ``eval_straight.py`` / ``blend_probe.py``
    while also supporting unsupervised 1-minute ``calibrate_adapter_unsupervised()`` on real or degraded robots.
    """

    def __init__(
        self,
        input_dim: int = 116,
        output_dim: int = 9,
        hidden_size: int = 256,
        num_layers: int = 2,
        latent_dim: int = 128,
        action_dim: int | None = None,
        joint_dim: int | None = None,
    ):
        super().__init__(input_dim, output_dim)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        # Default joint_dim/action_dim heuristic if not explicitly passed (G1: 29 joints -> 58 q+dq, 29 action)
        inferred_dof = input_dim // 4 if input_dim % 4 == 0 else max(1, input_dim // 3)
        self.action_dim = action_dim if action_dim is not None else inferred_dof
        self.joint_dim = joint_dim if joint_dim is not None else 2 * inferred_dof

        self.body_adapter = BodyAdapter(input_dim, latent_dim)
        self.physics_core = SharedPhysicsCore(latent_dim, hidden_size, num_layers)
        self.teacher_head = TeacherReadoutHead(hidden_size, output_dim)
        self.next_joint_predictor = NextJointPredictor(hidden_size, self.action_dim, self.joint_dim)

        self.register_buffer("joint_mean", torch.zeros(self.joint_dim))
        self.register_buffer("joint_std", torch.ones(self.joint_dim))

    def encode_latent(self, inputs: torch.Tensor) -> torch.Tensor:
        normed = self.normalize(inputs)
        emb = self.body_adapter(normed)
        return self.physics_core(emb)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.teacher_head(self.encode_latent(inputs))

    def predict_next_joint(self, inputs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z = self.encode_latent(inputs)
        pred_norm = self.next_joint_predictor(z, action)
        return pred_norm * self.joint_std + self.joint_mean

    def fit_next_joint_head(
        self,
        histories: torch.Tensor,
        actions: torch.Tensor,
        next_joints: torch.Tensor,
        epochs: int = 25,
        batch_size: int = 512,
        lr: float = 1.0e-3,
    ) -> dict[str, float]:
        """Train ``NextJointPredictor`` on nominal sim data with BodyAdapter + SharedPhysicsCore frozen."""
        device = next(self.parameters()).device
        with torch.no_grad():
            self.joint_mean.copy_(next_joints.mean(dim=0).to(device))
            self.joint_std.copy_(next_joints.std(dim=0).clamp_min(1.0e-6).to(device))

        _set_trainable(self.body_adapter, False)
        _set_trainable(self.physics_core, False)
        _set_trainable(self.teacher_head, False)
        _set_trainable(self.next_joint_predictor, True)

        opt = torch.optim.Adam(self.next_joint_predictor.parameters(), lr=lr)
        n = histories.shape[0]
        target_norm = (next_joints.to(device) - self.joint_mean) / self.joint_std
        actions_d = actions.to(device)
        first_loss, last_loss = 0.0, 0.0

        self.eval()
        self.next_joint_predictor.train()
        for ep in range(epochs):
            perm = torch.randperm(n, device=histories.device)
            ep_loss, batches = 0.0, 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                with torch.no_grad():
                    z = self.encode_latent(histories[idx].to(device))
                pred = self.next_joint_predictor(z, actions_d[idx])
                loss = nn.functional.mse_loss(pred, target_norm[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                batches += 1
            mean_loss = ep_loss / max(batches, 1)
            if ep == 0:
                first_loss = mean_loss
            last_loss = mean_loss

        _set_trainable(self.body_adapter, True)
        _set_trainable(self.physics_core, True)
        _set_trainable(self.teacher_head, True)
        self.eval()
        return {"next_joint_loss_start": first_loss, "next_joint_loss_end": last_loss}

    def calibrate_adapter_unsupervised(
        self,
        histories: torch.Tensor,
        actions: torch.Tensor,
        next_joints: torch.Tensor,
        steps: int = 80,
        batch_size: int = 256,
        lr: float = 5.0e-4,
        weight_decay: float = 1.0e-4,
    ) -> dict[str, float]:
        """Unsupervised ~1-minute recalibration: freeze Core + Heads, adapt BodyAdapter only.

        Uses zero privileged labels (no IMU, no mocap) — only next-step joint encoders ``(q_{t+1}, dq_{t+1})``.
        """
        device = next(self.parameters()).device
        _set_trainable(self.body_adapter, True)
        _set_trainable(self.physics_core, False)
        _set_trainable(self.teacher_head, False)
        _set_trainable(self.next_joint_predictor, False)

        # Keep LSTM in train-grad-enabled eval mode (cuDNN RNN backward requires training=True or disabled cudnn)
        self.eval()
        self.body_adapter.train()
        opt = torch.optim.AdamW(self.body_adapter.parameters(), lr=lr, weight_decay=weight_decay)

        target_norm = (next_joints.to(device) - self.joint_mean) / self.joint_std
        actions_d = actions.to(device)
        n = histories.shape[0]
        first_loss, last_loss = 0.0, 0.0

        with torch.backends.cudnn.flags(enabled=False):
            for step in range(steps):
                idx = torch.randint(0, n, (min(batch_size, n),), device=histories.device)
                z = self.encode_latent(histories[idx].to(device))
                pred = self.next_joint_predictor(z, actions_d[idx])
                loss = nn.functional.mse_loss(pred, target_norm[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.body_adapter.parameters(), 1.0)
                opt.step()
                if step == 0:
                    first_loss = float(loss.item())
                last_loss = float(loss.item())

        self.eval()
        return {"calib_loss_start": first_loss, "calib_loss_end": last_loss, "steps": steps, "samples": n}

    def config(self) -> dict:
        return {
            "type": "MODULAR",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "latent_dim": self.latent_dim,
            "action_dim": self.action_dim,
            "joint_dim": self.joint_dim,
        }
