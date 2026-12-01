"""Observation builder, source switching and the safety watchdog.

The teacher reads a 495-D vector, term-major with a 5-frame history per term,
oldest frame first (``schema.PPO_WALK_TERM_LAYOUT``). Each of the three base
state terms can come from a different source.

* ``imu``    gyro and quaternion of the pelvis IMU (angular velocity, gravity)
* ``jose``   the JOSE estimate
* ``truth``  simulator ground truth (MuJoCo backend only)
* ``zero``   zeros (linear velocity only, a lower bound)

Switching a source only changes what is written into the ring from then on, so
the history fills with the new source over five policy steps, exactly as the
adapter's ring does in training after the first estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .g1_spec import TERMS, G1DeploySpec

TERM_NAMES = [t[0] for t in TERMS]


def projected_gravity_from_quat(wxyz: np.ndarray) -> np.ndarray:
    """Gravity direction (0, 0, -1) expressed in the body frame."""
    w, x, y, z = wxyz / max(np.linalg.norm(wxyz), 1e-9)
    # third row of R (world_from_body), negated, is R^T (0, 0, -1)
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def tilt_deg(g: np.ndarray) -> float:
    g = g / max(np.linalg.norm(g), 1e-9)
    return float(np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0))))


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = a / max(np.linalg.norm(a), 1e-9)
    b = b / max(np.linalg.norm(b), 1e-9)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


class ObsBuilder:
    def __init__(self, spec: G1DeploySpec):
        self.spec = spec
        self.h = spec.history
        self.rings: dict[str, np.ndarray] | None = None

    def reset(self) -> None:
        self.rings = None

    def push(self, frame: dict[str, np.ndarray]) -> np.ndarray:
        """Append one frame (raw units, policy joint order) and return the flat vector."""
        scaled = {name: np.asarray(frame[name], dtype=np.float64) * scale for name, _, scale in TERMS}
        if self.rings is None:  # Isaac Lab fills the whole history with the first frame
            self.rings = {n: np.tile(v, (self.h, 1)) for n, v in scaled.items()}
        else:
            for n, v in scaled.items():
                self.rings[n] = np.roll(self.rings[n], -1, axis=0)
                self.rings[n][-1] = v
        return np.concatenate([self.rings[n].reshape(-1) for n in TERM_NAMES]).astype(np.float32)


@dataclass
class Sources:
    lin: str = "jose"
    ang: str = "imu"
    grav: str = "imu"

    def as_dict(self) -> dict:
        return {"lin": self.lin, "ang": self.ang, "grav": self.grav}


@dataclass
class WatchdogCfg:
    stale_s: float = 0.02          # lowstate older than this, damp
    fall_tilt_deg: float = 50.0    # IMU tilt beyond this, damp
    jose_gate_deg: float = 15.0    # JOSE vs IMU gravity disagreement that reverts to the IMU
    jose_gate_steps: int = 5       # consecutive policy steps over the gate
    jose_max_lin: float = 2.0      # |v| estimate beyond this, revert
    joint_vel_max: float = 25.0    # any |dq| beyond this, damp


@dataclass
class Watchdog:
    cfg: WatchdogCfg = field(default_factory=WatchdogCfg)
    over: int = 0
    events: list = field(default_factory=list)

    def check(self, t: float, age_s: float, g_imu: np.ndarray, dq: np.ndarray,
              jose_out: np.ndarray | None, jose_warm: bool, sources: Sources) -> str:
        """Returns 'ok', 'revert' (attitude back to the IMU), 'revert_lin' (linear velocity to zero) or 'damp'."""
        c = self.cfg
        if age_s > c.stale_s:
            return self._ev(t, "damp", f"lowstate stale {age_s * 1e3:.1f} ms")
        if tilt_deg(g_imu) > c.fall_tilt_deg:
            return self._ev(t, "damp", f"IMU tilt {tilt_deg(g_imu):.1f} deg")
        if np.max(np.abs(dq)) > c.joint_vel_max:
            return self._ev(t, "damp", f"joint velocity {np.max(np.abs(dq)):.1f} rad/s")
        att_jose = sources.ang == "jose" or sources.grav == "jose"
        lin_jose = sources.lin == "jose"
        if jose_out is not None and (att_jose or lin_jose):
            if att_jose and not jose_warm:
                return self._ev(t, "revert", "JOSE not warm")
            bad_att = att_jose and angle_between_deg(jose_out[6:9], g_imu) > c.jose_gate_deg
            bad_lin = lin_jose and np.linalg.norm(jose_out[0:3]) > c.jose_max_lin
            self.over = self.over + 1 if (bad_att or bad_lin) else 0
            if self.over >= c.jose_gate_steps:
                self.over = 0
                return self._ev(t, "revert_lin" if (bad_lin and not bad_att) else "revert",
                                "JOSE linear velocity out of range" if (bad_lin and not bad_att) else "JOSE attitude disagrees with the IMU beyond the gate")
        return "ok"

    def _ev(self, t, kind, msg):
        self.events.append({"t": t, "kind": kind, "msg": msg})
        return kind


def compute_pd(spec: G1DeploySpec, q_target_sdk, q_sdk, dq_sdk, kp=None, kd=None) -> np.ndarray:
    kp = spec.kp_sdk if kp is None else kp
    kd = spec.kd_sdk if kd is None else kd
    tau = kp * (q_target_sdk - q_sdk) - kd * dq_sdk
    return np.clip(tau, -spec.effort_sdk, spec.effort_sdk)
