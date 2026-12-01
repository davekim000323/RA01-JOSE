"""Self-collision checks on Unitree's G1 MJCF, used to keep calibration motions safe.

The URDF limits allow poses where the arm passes through the torso or the hands
hit the pelvis (shoulder roll inward of about -0.1 rad at the default pose, for
example). Every target the calibration script sends is checked here first.
"""

from __future__ import annotations

import numpy as np

from .g1_spec import SDK_JOINT_NAMES


class SelfCollision:
    def __init__(self, xml: str):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                              for n in SDK_JOINT_NAMES])
        self.m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.baseline: dict[tuple[str, str], float] = {}

    def set_baseline(self, q_sdk: np.ndarray, margin: float = 0.05) -> None:
        """Pairs already close at a reference pose (elbow and wrist shells, for example)
        count only if they get 1 cm closer than at the reference."""
        self.baseline = {}
        for a, b, dist in self.pairs(q_sdk, margin):
            key = tuple(sorted((a, b)))
            self.baseline[key] = min(dist, self.baseline.get(key, np.inf))

    def pairs(self, q_sdk: np.ndarray, margin: float = 0.01) -> list[tuple[str, str, float]]:
        """Robot-robot geom pairs closer than ``margin`` metres (base floating 2 m up)."""
        mj, m, d = self.mj, self.m, self.d
        d.qpos[:] = 0.0
        d.qpos[2] = 2.0
        d.qpos[3] = 1.0
        d.qpos[self.qadr] = q_sdk
        saved = m.geom_margin.copy()
        m.geom_margin[:] = margin
        mj.mj_forward(m, d)
        m.geom_margin[:] = saved
        out = []
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 == 0 or b2 == 0 or c.dist >= margin:
                continue
            out.append((mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b1), mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b2), float(c.dist)))
        return out

    def hits(self, q_sdk: np.ndarray, margin: float = 0.02) -> list[tuple[str, str, float]]:
        out = []
        for a, b, dist in self.pairs(q_sdk, margin):
            ref = self.baseline.get(tuple(sorted((a, b))))
            if ref is None or dist < ref - 0.01:
                out.append((a, b, dist))
        return out

    def free(self, q_sdk: np.ndarray, margin: float = 0.02) -> bool:
        return not self.hits(q_sdk, margin)

    def safe_interval(self, j: int, base: np.ndarray, lo: float, hi: float, step: float = 0.02,
                      margin: float = 0.03, back_off: float = 0.05) -> tuple[float, float]:
        """Largest interval around ``base[j]`` inside [lo, hi] with no self-contact, others at ``base``."""
        q = base.copy()
        start = float(np.clip(base[j], lo, hi))
        ends = []
        for sgn, bound in ((-1, lo), (1, hi)):
            x = start
            while (x - bound) * sgn < 0:
                nxt = x + sgn * step
                q[j] = nxt
                if not self.free(q, margin):
                    break
                x = nxt
            ends.append(x)
        a, b = ends[0] + (back_off if ends[0] > lo + 1e-9 else 0.0), ends[1] - (back_off if ends[1] < hi - 1e-9 else 0.0)
        return (a, b) if b > a else (start, start)

    def trajectory_free(self, fun, T: float, dt: float = 0.1, margin: float = 0.02) -> tuple[bool, float | None]:
        for t in np.arange(0.0, T + 1e-9, dt):
            if not self.free(fun(t), margin):
                return False, float(t)
        return True, None
