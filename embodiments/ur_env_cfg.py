"""Isaac Lab Universal Robots (UR10e + Robotiq 2F-85 1-DoF gripper) JOSE environments.

Matches the 6-DoF UR kinematic chain + 1-DoF Robotiq gripper for our Korean UR5 arm track:
  1. ``URUnknownMassEstimatorEnvCfg`` (JOSE-favored): randomized payload mass U[0.1, 2.0] kg.
  2. ``URUnseenPoseEstimatorEnvCfg`` (Camera S-A-favored negative control): random unseen cube pose.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import isaaclab.envs.mdp as mdp
from isaaclab_assets.robots.universal_robots import UR10e_ROBOTIQ_2F_85_CFG
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg
from isaaclab_tasks.manager_based.manipulation.lift import mdp as lift_mdp


def _object_mass_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    obj = env.scene["object"]
    masses = obj.root_physx_view.get_masses().to(env.device)
    return masses.reshape(env.num_envs, 1)


@configclass
class URUnknownMassPolicyObsCfg(ObsGroup):
    payload_mass = ObsTerm(func=_object_mass_obs)
    object_position = ObsTerm(func=lift_mdp.object_position_in_robot_root_frame)
    target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class URUnseenPosePolicyObsCfg(ObsGroup):
    object_position = ObsTerm(func=lift_mdp.object_position_in_robot_root_frame)
    target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


def _configure_ur_robot(cfg: FrankaCubeLiftEnvCfg) -> None:
    cfg.scene.robot = UR10e_ROBOTIQ_2F_85_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.actions.arm_action = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["shoulder_.*", "elbow_joint", "wrist_.*"],
        scale=0.5,
        use_default_offset=True,
    )
    cfg.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.0},
        close_command_expr={"finger_joint": 0.75},
    )
    cfg.commands.object_pose.body_name = "wrist_3_link"
    cfg.scene.ee_frame.prim_path = "{ENV_REGEX_NS}/Robot/base_link"
    cfg.scene.ee_frame.target_frames[0].prim_path = "{ENV_REGEX_NS}/Robot/wrist_3_link"


@configclass
class URUnknownMassEstimatorEnvCfg(FrankaCubeLiftEnvCfg):
    """UR arm + Robotiq 2F-85 lifting unknown payload mass U[0.1, 2.0] kg."""

    def __post_init__(self):
        super().__post_init__()
        _configure_ur_robot(self)
        self.observations.policy = URUnknownMassPolicyObsCfg()
        self.events.randomize_cube_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("object"),
                "mass_distribution_params": (0.1, 2.0),
                "operation": "abs",
            },
        )


@configclass
class URUnseenPoseEstimatorEnvCfg(FrankaCubeLiftEnvCfg):
    """UR arm + Robotiq 2F-85 picking cube at random unseen pose (negative control for joint-only JOSE)."""

    def __post_init__(self):
        super().__post_init__()
        _configure_ur_robot(self)
        self.observations.policy = URUnseenPosePolicyObsCfg()


class _URBaseEstimatorEnv(ManagerBasedRLEnv):
    @property
    def robot(self):
        return self.scene["robot"]

    def get_estimator_joint_state(self) -> tuple[torch.Tensor, torch.Tensor, tuple[str, ...]]:
        data = self.robot.data
        return data.joint_pos, data.joint_vel, tuple(data.joint_names)

    def get_distillation_sensor_state(self) -> dict[str, torch.Tensor]:
        data = self.robot.data
        return {
            "joint_position": data.joint_pos,
            "joint_velocity": data.joint_vel,
            "previous_action": self.action_manager.action,
            "object_position": lift_mdp.object_position_in_robot_root_frame(self),
            "target_object_position": self.command_manager.get_command("object_pose"),
        }


class URUnknownMassEstimatorEnv(_URBaseEstimatorEnv):
    def get_estimator_target(self) -> torch.Tensor:
        return _object_mass_obs(self)


class URUnseenPoseEstimatorEnv(_URBaseEstimatorEnv):
    def get_estimator_target(self) -> torch.Tensor:
        return lift_mdp.object_position_in_robot_root_frame(self)
