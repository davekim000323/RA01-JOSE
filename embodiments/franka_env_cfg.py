"""Isaac Lab Franka Panda + 1-DoF gripper JOSE environments (contrasting probe pair).

1. ``FrankaUnknownMassEstimatorEnvCfg`` (JOSE-favored cell): cube mass randomized
   U[0.05, 1.5] kg, cube pose deployable, privileged target = (payload_mass, ee_z_vel).
   Mass is physically deducible from arm joint torques once lifted.
2. ``FrankaUnseenPoseEstimatorEnvCfg`` (Distill / Camera S-A-favored cell): cube spawns
   at a random pose on the table and ``object_position`` (3-D) is privileged. Unobservable
   from joint encoders before contact, so the probe should predict S-A (vision) wins.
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
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg
from isaaclab_tasks.manager_based.manipulation.lift import mdp as lift_mdp


def _object_mass_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged cube mass in kg, shape (num_envs, 1)."""
    obj = env.scene["object"]
    masses = obj.root_physx_view.get_masses().to(env.device)
    return masses.reshape(env.num_envs, 1)


@configclass
class FrankaUnknownMassPolicyObsCfg(ObsGroup):
    """Privileged payload mass first, followed by deployable pose, goal, joints and action."""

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
class FrankaUnseenPosePolicyObsCfg(ObsGroup):
    """Privileged 3-D cube position first (unobservable from joints alone), followed by deployable terms."""

    object_position = ObsTerm(func=lift_mdp.object_position_in_robot_root_frame)
    target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class FrankaUnknownMassEstimatorEnvCfg(FrankaCubeLiftEnvCfg):
    """Franka cube lift with randomized unknown payload mass U[0.05, 1.5] kg."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = FrankaUnknownMassPolicyObsCfg()
        self.events.randomize_cube_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("object"),
                "mass_distribution_params": (0.05, 1.5),
                "operation": "abs",
            },
        )


@configclass
class FrankaUnseenPoseEstimatorEnvCfg(FrankaCubeLiftEnvCfg):
    """Franka cube lift where random cube pose is privileged (negative control for joint-only JOSE)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = FrankaUnseenPosePolicyObsCfg()


class _FrankaBaseEstimatorEnv(ManagerBasedRLEnv):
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


class FrankaUnknownMassEstimatorEnv(_FrankaBaseEstimatorEnv):
    """1-D privileged target: payload mass (kg)."""

    def get_estimator_target(self) -> torch.Tensor:
        return _object_mass_obs(self)


class FrankaUnseenPoseEstimatorEnv(_FrankaBaseEstimatorEnv):
    """3-D privileged target: unseen cube position in robot root frame (m)."""

    def get_estimator_target(self) -> torch.Tensor:
        return lift_mdp.object_position_in_robot_root_frame(self)
