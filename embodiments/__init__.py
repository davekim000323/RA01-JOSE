"""Unified Isaac Lab Go1 and Franka task registrations for JOSE cross-embodiment experiments.

Imports gymnasium only so importing before ``AppLauncher`` pulls in no Isaac Lab module.
"""

from __future__ import annotations

import gymnasium as gym

_PKG = __name__.rsplit(".", 1)[0]

# --- Unitree Go1 (12-DoF quadruped) ---

gym.register(
    id="Isaac-Go1-PPO-Slope-Estimator-JOSE-v0",
    entry_point=f"{_PKG}.embodiments.go1_env_cfg:Go1EstimatorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PKG}.embodiments.go1_env_cfg:Go1SlopeEstimatorEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.config.go1.agents.rsl_rl_ppo_cfg:UnitreeGo1RoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Go1-PPO-Handstand-Estimator-JOSE-v0",
    entry_point=f"{_PKG}.embodiments.go1_env_cfg:Go1EstimatorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PKG}.embodiments.go1_env_cfg:Go1HandstandEstimatorEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.locomotion.velocity.config.go1.agents.rsl_rl_ppo_cfg:UnitreeGo1RoughPPORunnerCfg",
    },
)

# --- Franka Panda + 1-DoF parallel gripper (7 arm + 2 finger joints) ---

gym.register(
    id="Isaac-Franka-Lift-UnknownMass-Estimator-JOSE-v0",
    entry_point=f"{_PKG}.embodiments.franka_env_cfg:FrankaUnknownMassEstimatorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PKG}.embodiments.franka_env_cfg:FrankaUnknownMassEstimatorEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg:LiftCubePPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-Lift-UnseenPose-Estimator-JOSE-v0",
    entry_point=f"{_PKG}.embodiments.franka_env_cfg:FrankaUnseenPoseEstimatorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PKG}.embodiments.franka_env_cfg:FrankaUnseenPoseEstimatorEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg:LiftCubePPORunnerCfg",
    },
)

# --- Universal Robots (6-DoF UR arm + 1-DoF Robotiq 2F-85 gripper) ---

gym.register(
    id="Isaac-UR-Lift-UnknownMass-Estimator-JOSE-v0",
    entry_point=f"{_PKG}.embodiments.ur_env_cfg:URUnknownMassEstimatorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PKG}.embodiments.ur_env_cfg:URUnknownMassEstimatorEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg:LiftCubePPORunnerCfg",
    },
)

gym.register(
    id="Isaac-UR-Lift-UnseenPose-Estimator-JOSE-v0",
    entry_point=f"{_PKG}.embodiments.ur_env_cfg:URUnseenPoseEstimatorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PKG}.embodiments.ur_env_cfg:URUnseenPoseEstimatorEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg:LiftCubePPORunnerCfg",
    },
)
