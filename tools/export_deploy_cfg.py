"""Export what the G1 deploy node needs from a live Isaac Lab env, run once per teacher.

Writes three files next to ``--out``.

* ``deploy_cfg.json``  joint order, default pose, PD gains, effort limits, action
  scale, policy period and observation size, read from the env itself, so
  ``deploy/g1_spec.py`` is checked against the truth rather than trusted.
* ``policy.pt``        the teacher as TorchScript (Isaac Lab's exporter, any
  observation normalizer included).
* ``reference.npz``    one env rolled out for ``--steps`` policy steps with the raw
  signals (joint state, base state, command) next to the policy observation and
  action the env produced. ``python -m deploy.selftest --reference reference.npz``
  rebuilds every observation from the raw signals and checks it bit for bit,
  then checks that ``policy.pt`` reproduces every action.

Example
    python tools/export_deploy_cfg.py --task Isaac-G1-PPO-Walk-SteepSlope-JOSE-v0 --headless \\
        --checkpoint logs/rsl_rl/isaac_g1_ppo_walk_steepslope_jose_v0/2026-11-25_14-48-30/model_6998.pt \\
        --out deploy_bundle/steep
"""

import argparse

from isaaclab.app import AppLauncher

from jose.ppo_walk.utils import cli_args  # isort: skip

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="output directory")
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--command", type=float, nargs=3, default=(0.5, 0.0, 0.0))
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, handle_deprecated_rsl_rl_cfg  # noqa: E402

import jose  # noqa: F401,E402
from jose.ppo_walk.utils.parser_cfg import parse_env_cfg  # noqa: E402


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=True,
                            entry_point_key="play_env_cfg_entry_point")
    env_cfg.observations.policy.enable_corruption = False
    for name in ("push_robot", "base_external_force_torque"):
        if hasattr(env_cfg.events, name):
            setattr(env_cfg.events, name, None)
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    cx, cy, cz = args_cli.command
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.ranges.lin_vel_x, cmd_cfg.ranges.lin_vel_y, cmd_cfg.ranges.ang_vel_z = (cx, cx), (cy, cy), (cz, cz)
    cmd_cfg.rel_standing_envs = 0.0
    env_cfg.episode_length_s = max(env_cfg.episode_length_s, 2 * args_cli.steps * env_cfg.sim.dt * env_cfg.decimation)
    env = gym.make(args_cli.task, cfg=env_cfg)
    core = env.unwrapped
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(retrieve_file_path(args_cli.checkpoint))
    policy = runner.get_inference_policy(device=core.device)

    robot = core.scene["robot"]
    data = robot.data
    act_term = core.action_manager.get_term(core.action_manager.active_terms[0])
    scale = act_term.cfg.scale
    obs_cfg = env_cfg.observations.policy
    cfg = {
        "task": args_cli.task,
        "checkpoint": args_cli.checkpoint,
        "joint_names": list(data.joint_names),
        "default_joint_pos": data.default_joint_pos[0].tolist(),
        "stiffness": data.joint_stiffness[0].tolist() if hasattr(data, "joint_stiffness") else None,
        "damping": data.joint_damping[0].tolist() if hasattr(data, "joint_damping") else None,
        "effort_limit": (data.joint_effort_limits if hasattr(data, "joint_effort_limits") else data.joint_effort_limit)[0].tolist(),
        "action_scale": float(scale) if isinstance(scale, (int, float)) else scale,
        "action_offset_is_default": bool(getattr(act_term.cfg, "use_default_offset", False)),
        "policy_dt": float(core.step_dt),
        "history_length": int(getattr(obs_cfg, "history_length", 1) or 1),
        "policy_obs_dim": int(core.observation_manager.group_obs_dim["policy"][0]),
        "policy_terms": list(core.observation_manager.active_terms["policy"]),
        "body_names": list(data.body_names),
    }
    with open(os.path.join(args_cli.out, "deploy_cfg.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    # Isaac Lab's exporter, the same call its play script makes
    actor = getattr(runner.alg, "policy", None) or runner.alg.actor_critic
    normalizer = getattr(runner, "obs_normalizer", None) or getattr(actor, "actor_obs_normalizer", None)
    export_policy_as_jit(actor, normalizer, path=args_cli.out, filename="policy.pt")

    # Reference rollout. The command is pinned through its sampling ranges (set
    # before gym.make), so the env's own command manager produces it and every
    # observation comes straight from the env, never from an extra compute() call
    # that would push a second frame into the history buffers.
    obs = wrapped.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    cmd_term = core.command_manager.get_term("base_velocity")
    rec = {k: [] for k in ("policy_obs", "action", "joint_pos", "joint_vel", "lin_vel_b", "ang_vel_b",
                           "projected_gravity_b", "command", "applied_torque")}
    for _ in range(args_cli.steps):
        with torch.inference_mode():
            act = policy(obs)
        rec["policy_obs"].append(obs["policy"][0].cpu().numpy())
        rec["action"].append(act[0].cpu().numpy())
        rec["joint_pos"].append(data.joint_pos[0].cpu().numpy())
        rec["joint_vel"].append(data.joint_vel[0].cpu().numpy())
        rec["lin_vel_b"].append(data.root_lin_vel_b[0].cpu().numpy())
        rec["ang_vel_b"].append(data.root_ang_vel_b[0].cpu().numpy())
        rec["projected_gravity_b"].append(data.projected_gravity_b[0].cpu().numpy())
        rec["command"].append(cmd_term.command[0].cpu().numpy())
        rec["applied_torque"].append(data.applied_torque[0].cpu().numpy())
        obs, _, dones, _ = wrapped.step(act)
        if bool(dones.any()):
            break
    np.savez_compressed(os.path.join(args_cli.out, "reference.npz"), joint_names=np.array(cfg["joint_names"]),
                        **{k: np.stack(v) for k, v in rec.items()})
    print(f"[export] wrote deploy_cfg.json, policy.pt and reference.npz ({len(rec['action'])} steps) to {args_cli.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
