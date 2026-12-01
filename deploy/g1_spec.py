"""Static G1 29-DOF deployment spec, mirrored from the training configs.

Every number here must match what the teacher saw in Isaac Lab. The values are
copied from ``ppo_walk/g1_asset.py`` (gains, effort limits, default pose),
``ppo_walk/walk_env_cfg.py`` (action scale, command ranges, timing) and
``schema.py`` (observation layout). ``tools/export_deploy_cfg.py`` dumps the same
quantities from a live Isaac Lab env, and :func:`load_spec` prefers that file when
it is given, so a silent drift between this module and the training code shows
up as a mismatch report instead of a wrong robot.

Two joint orders exist.

* SDK order, the motor index in ``LowCmd_``/``LowState_``. It equals
  ``schema.G1_JOINT_NAMES``, which is also the order of the JOSE estimator input.
* Policy order, ``ArticulationData.joint_names`` in Isaac Lab. It is the
  breadth-first order of the articulation tree, which interleaves left, right and
  waist. Policy observations (``joint_pos_rel``, ``joint_vel_rel``,
  ``last_action``) and actions use this order.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SDK_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = REPO_ROOT / "usd" / "g1_29dof_rev_1_0.urdf"

# ---- ppo_walk/g1_asset.py ------------------------------------------------------
DEFAULT_POS = {
    "left_hip_pitch_joint": -0.1, "right_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3, ".*_ankle_pitch_joint": -0.2, ".*_shoulder_pitch_joint": 0.3,
    "left_shoulder_roll_joint": 0.25, "right_shoulder_roll_joint": -0.25, ".*_elbow_joint": 0.97,
    "left_wrist_roll_joint": 0.15, "right_wrist_roll_joint": -0.15,
}
# (pattern, kp, kd, effort limit) in the order Isaac Lab resolves actuator groups.
ACTUATORS = (
    (r".*_hip_pitch_.*|.*_hip_yaw_.*", 100.0, 2.0, 88.0),
    (r"waist_yaw_joint", 200.0, 5.0, 88.0),
    (r".*_hip_roll_.*", 100.0, 2.0, 139.0),
    (r".*_knee_.*", 150.0, 4.0, 139.0),
    (r".*_shoulder_.*|.*_elbow_.*|.*_wrist_roll.*", 40.0, 1.0, 25.0),
    (r".*_ankle_.*", 40.0, 2.0, 25.0),
    (r"waist_roll_joint|waist_pitch_joint", 40.0, 5.0, 25.0),
    (r".*_wrist_pitch.*|.*_wrist_yaw.*", 40.0, 1.0, 5.0),
)

# ---- ppo_walk/walk_env_cfg.py ----------------------------------------------------
ACTION_SCALE = 0.25
POLICY_DT = 0.02           # sim.dt 0.005 x decimation 4
HISTORY = 5
CMD_RANGES = {"vx": (0.0, 1.0), "vy": (-0.5, 0.5), "wz": (-1.0, 1.0)}
# ---- schema.PPO_WALK_TERM_LAYOUT -------------------------------------------------
TERMS = (  # name, per-frame dim, scale
    ("base_lin_vel", 3, 1.0), ("base_ang_vel", 3, 0.2), ("projected_gravity", 3, 1.0),
    ("velocity_commands", 3, 1.0), ("joint_pos_rel", 29, 1.0), ("joint_vel_rel", 29, 0.05),
    ("last_action", 29, 1.0),
)
POLICY_OBS_DIM = sum(d for _, d, _ in TERMS) * HISTORY  # 495


def urdf_bfs_joint_order(urdf: Path = URDF_PATH) -> tuple[str, ...]:
    """Breadth-first order of the movable joints, the order PhysX articulations expose.

    Children are visited in the order they appear in the URDF, which is the order
    the URDF importer writes them to the USD.
    """
    root = ET.parse(urdf).getroot()
    children: dict[str, list[tuple[str, str]]] = {}
    child_links = set()
    for j in root.findall("joint"):
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        children.setdefault(parent, []).append((j.get("name"), child, j.get("type")))
        child_links.add(child)
    roots = [l.get("name") for l in root.findall("link") if l.get("name") not in child_links]
    order, frontier = [], list(roots)
    while frontier:
        nxt = []
        for link in frontier:
            for name, child, jtype in children.get(link, []):
                if jtype in ("revolute", "continuous", "prismatic"):
                    order.append(name)
                nxt.append(child)
        frontier = nxt
    return tuple(order)


def _match(name: str, table: dict) -> float:
    for pat, val in table.items():
        if re.fullmatch(pat, name):
            return val
    return 0.0


@dataclass
class G1DeploySpec:
    policy_joint_names: tuple[str, ...]
    sdk_joint_names: tuple[str, ...] = SDK_JOINT_NAMES
    action_scale: float = ACTION_SCALE
    policy_dt: float = POLICY_DT
    history: int = HISTORY
    source: str = "g1_spec.py defaults"
    default_pos_sdk: np.ndarray = field(default=None)
    kp_sdk: np.ndarray = field(default=None)
    kd_sdk: np.ndarray = field(default=None)
    effort_sdk: np.ndarray = field(default=None)

    def __post_init__(self):
        if sorted(self.policy_joint_names) != sorted(self.sdk_joint_names):
            raise ValueError("policy and SDK joint sets differ")
        if self.default_pos_sdk is None:
            self.default_pos_sdk = np.array([_match(n, DEFAULT_POS) for n in self.sdk_joint_names])
        if self.kp_sdk is None:
            kp, kd, eff = [], [], []
            for n in self.sdk_joint_names:
                for pat, p, d, e in ACTUATORS:
                    if re.fullmatch(pat, n):
                        kp.append(p); kd.append(d); eff.append(e)
                        break
                else:
                    raise ValueError(f"no actuator group for {n}")
            self.kp_sdk, self.kd_sdk, self.effort_sdk = map(np.array, (kp, kd, eff))
        # index maps, policy[i] = sdk[p2s[i]] and sdk[j] = policy[s2p[j]]
        self.p2s = np.array([self.sdk_joint_names.index(n) for n in self.policy_joint_names])
        self.s2p = np.array([self.policy_joint_names.index(n) for n in self.sdk_joint_names])

    def to_policy(self, sdk_vec: np.ndarray) -> np.ndarray:
        return sdk_vec[..., self.p2s]

    def to_sdk(self, policy_vec: np.ndarray) -> np.ndarray:
        return policy_vec[..., self.s2p]

    def describe(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        return d


def load_spec(exported: str | Path | None = None) -> G1DeploySpec:
    """Spec from ``tools/export_deploy_cfg.py`` output when given, else the defaults.

    When both exist, the defaults are checked against the export and every
    difference is printed, because a difference means this file is stale.
    """
    default = G1DeploySpec(policy_joint_names=urdf_bfs_joint_order())
    if exported is None:
        return default
    e = json.loads(Path(exported).read_text())
    names = tuple(e["joint_names"])
    sdk = list(SDK_JOINT_NAMES)
    def to_sdk(vals):
        return np.array([vals[names.index(n)] for n in sdk], dtype=float)
    spec = G1DeploySpec(
        policy_joint_names=names, action_scale=float(e["action_scale"]), policy_dt=float(e["policy_dt"]),
        history=int(e["history_length"]), source=str(exported),
        default_pos_sdk=to_sdk(e["default_joint_pos"]), kp_sdk=to_sdk(e["stiffness"]),
        kd_sdk=to_sdk(e["damping"]), effort_sdk=to_sdk(e["effort_limit"]),
    )
    diffs = []
    if spec.policy_joint_names != default.policy_joint_names:
        diffs.append("policy joint order")
    for k in ("default_pos_sdk", "kp_sdk", "kd_sdk", "effort_sdk"):
        if not np.allclose(getattr(spec, k), getattr(default, k), atol=1e-6):
            diffs.append(k)
    for k in ("action_scale", "policy_dt", "history"):
        if abs(getattr(spec, k) - getattr(default, k)) > 1e-9:
            diffs.append(k)
    if e.get("policy_obs_dim") not in (None, POLICY_OBS_DIM):
        diffs.append(f"policy_obs_dim {e.get('policy_obs_dim')}")
    if diffs:
        print("[g1_spec] export differs from g1_spec.py defaults in:", ", ".join(diffs), "-> using the export")
    return spec
