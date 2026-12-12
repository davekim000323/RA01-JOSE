"""Isaac Lab Unitree Go1 JOSE environments (steep slopes + IMU-free handstand).

Uses the exact same ``ManagerBasedRLEnv`` JOSE estimator interface as G1 so one
PyTorch pipeline trains, probes, and evaluates both robots identically.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import isaaclab.envs.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go1.rough_env_cfg import UnitreeGo1RoughEnvCfg

from ..ppo_walk.terrain_env_cfg import steep_slope_terrain_cfg


def _handstand_pitch_reward(env: ManagerBasedRLEnv, target_grav_x: float = 0.88, std: float = 0.25) -> torch.Tensor:
    """Reward tilting the trunk nose-down / rear-up toward a handstand (projected_gravity_b[:, 0] -> target)."""
    g = env.scene["robot"].data.projected_gravity_b
    err = (g[:, 0] - target_grav_x).square() + g[:, 1].square()
    return torch.exp(-err / (std * std))


def _rear_feet_air_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_height: float = 0.22) -> torch.Tensor:
    """Reward lifting rear feet above ``min_height`` while balancing on front legs."""
    z = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
    return torch.clamp((z - min_height) / 0.25, 0.0, 1.0).mean(dim=-1)


@configclass
class Go1JosePolicyObsCfg(ObsGroup):
    """Canonical privileged policy observation for Go1 JOSE (matches G1 term order).

    Privileged channels come first: base_lin_vel (3), base_ang_vel (3), projected_gravity (3),
    followed by deployable velocity_commands (3), joint_pos_rel (12), joint_vel_rel (12), last_action (12).
    """

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True
        self.history_length = 5


@configclass
class Go1SlopeEstimatorEnvCfg(UnitreeGo1RoughEnvCfg):
    """Go1 on steep slopes (6 to 27 deg) with the 9-D JOSE privileged base state."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = Go1JosePolicyObsCfg()
        self.scene.terrain.terrain_generator = steep_slope_terrain_cfg()
        self.scene.height_scanner = None


@configclass
class Go1HandstandEstimatorEnvCfg(UnitreeGo1RoughEnvCfg):
    """Go1 IMU-free handstand on flat ground (extreme pitch, rear feet lifted, 9-D privileged base state)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = Go1JosePolicyObsCfg()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.curriculum.terrain_levels = None
        # Keep zero forward/yaw command so the task focuses on stable handstand balance.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.rewards.track_lin_vel_xy_exp.weight = 0.0
        self.rewards.track_ang_vel_z_exp.weight = 0.0
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.flat_orientation_l2.weight = 0.0
        self.rewards.handstand_pitch = RewTerm(func=_handstand_pitch_reward, weight=4.0)
        self.rewards.rear_feet_lift = RewTerm(
            func=_rear_feet_air_reward,
            weight=3.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=["RL_foot", "RR_foot"])},
        )


class Go1EstimatorEnv(ManagerBasedRLEnv):
    """Go1 environment exposing JOSE's estimator hooks (9-D privileged base state)."""

    @property
    def robot(self):
        return self.scene["robot"]

    def get_estimator_target(self) -> torch.Tensor:
        data = self.robot.data
        return torch.cat((data.root_lin_vel_b, data.root_ang_vel_b, data.projected_gravity_b), dim=-1)

    def get_estimator_joint_state(self) -> tuple[torch.Tensor, torch.Tensor, tuple[str, ...]]:
        data = self.robot.data
        return data.joint_pos, data.joint_vel, tuple(data.joint_names)

    def get_distillation_sensor_state(self) -> dict[str, torch.Tensor]:
        data = self.robot.data
        return {
            "joint_position": data.joint_pos,
            "joint_velocity": data.joint_vel,
            "previous_action": self.action_manager.action,
            "quaternion_wxyz": data.root_quat_w,
            "angular_velocity": data.root_ang_vel_b,
            "projected_gravity": data.projected_gravity_b,
            "velocity_command": self.command_manager.get_command("base_velocity")[:, :3],
        }
