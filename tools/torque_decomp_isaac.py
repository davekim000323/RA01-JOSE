"""Isaac check (from the coordinator, lightly adapted). Rolls the steep teacher with straight commands on one
slope and logs solver force, applied_torque, q, qd, joint_acc, targets, gains, armature. Reports the RMS gap
solver - PD(end state) and the armature*qdd share.

python tools/torque_decomp_isaac.py --slope 0.4 --num-envs 64 --steps 300 --teacher-checkpoint logs/rsl_rl/isaac_g1_ppo_walk_steepslope_jose_v0/2026-11-25_14-48-30/model_6998.pt --output logs/jose_g1/torque_decomp_s04.npz --headless
"""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--slope", type=float, default=0.4)
p.add_argument("--task", default="Isaac-G1-PPO-Walk-SteepSlope-Estimator-JOSE-v0")
p.add_argument("--agent", default="rsl_rl_cfg_entry_point")
p.add_argument("--teacher-checkpoint", dest="teacher_checkpoint", required=True)
p.add_argument("--num-envs", dest="num_envs", type=int, default=64)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--seed", type=int, default=20042)
p.add_argument("--output", required=True)
AppLauncher.add_app_launcher_args(p)
args_cli, hydra_args = p.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import jose  # noqa: E402,F401  (registers the tasks)
from jose.estimator.adapters import make_policy_adapter  # noqa: E402
from jose.ppo_walk.terrain_env_cfg import fixed_slope_terrain_cfg  # noqa: E402
from jose.skrl_compat import force_skrl_isaaclab_reset  # noqa: E402
from jose.teacher_setup import build_env_and_teacher  # noqa: E402


def straight_commands(env_cfg, vx_range, episode_s):
    cmd = env_cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = tuple(vx_range)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    if getattr(cmd.ranges, "heading", None) is not None:
        cmd.ranges.heading = (0.0, 0.0)
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.0
    if hasattr(cmd, "rel_heading_envs"):
        cmd.rel_heading_envs = 0.0
    cmd.resampling_time_range = (episode_s + 100.0, episode_s + 100.0)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    torch.manual_seed(args_cli.seed)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.scene.terrain.terrain_generator = fixed_slope_terrain_cfg(args_cli.slope)
    env_cfg.scene.terrain.max_init_terrain_level = None
    if getattr(env_cfg, "curriculum", None) is not None and hasattr(env_cfg.curriculum, "terrain_levels"):
        env_cfg.curriculum.terrain_levels = None
    straight_commands(env_cfg, (0.3, 1.0), env_cfg.episode_length_s)
    env, teacher = build_env_and_teacher(
        args_cli.task, "ppo_walk", env_cfg, agent_cfg, str(Path(args_cli.teacher_checkpoint).resolve()),
        args_cli.device, seed=args_cli.seed,
    )
    adapter = make_policy_adapter("ppo_walk", env, "all")
    robot = adapter.core_env.scene["robot"]
    teacher.enable_training_mode(False, apply_to_models=True)
    force_skrl_isaaclab_reset(env)
    obs, _ = env.reset()
    d = robot.data
    log = {k: [] for k in ("solver", "applied", "computed", "q", "qd", "qdd", "target", "done")}
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            obs, _, term, trunc, _ = env.step(adapter.action(teacher, obs))
            log["solver"].append(robot.root_physx_view.get_dof_projected_joint_forces().cpu().numpy())
            log["applied"].append(d.applied_torque.cpu().numpy())
            log["computed"].append(d.computed_torque.cpu().numpy())
            log["q"].append(d.joint_pos.cpu().numpy())
            log["qd"].append(d.joint_vel.cpu().numpy())
            log["qdd"].append(d.joint_acc.cpu().numpy())
            log["target"].append(d.joint_pos_target.cpu().numpy())
            log["done"].append((term | trunc).flatten().cpu().numpy())
    out = {k: np.stack(v, 1) for k, v in log.items()}
    out["kp"] = d.joint_stiffness.cpu().numpy()
    out["kd"] = d.joint_damping.cpu().numpy()
    out["armature"] = d.joint_armature.cpu().numpy()
    out["limit"] = d.joint_effort_limits.cpu().numpy()
    out["joint_names"] = np.array(d.joint_names)
    np.savez_compressed(args_cli.output, **out)
    report(out)
    env.close()


def report(o):
    alive = np.cumsum(o["done"], 1) == 0
    alive[:, :10] = False
    m = alive[..., None].repeat(o["q"].shape[-1], -1)
    kp, kd, arm = o["kp"][:, None], o["kd"][:, None], o["armature"][:, None]
    pd_end = np.clip(kp * (o["target"] - o["q"]) - kd * o["qd"], -o["limit"][:, None], o["limit"][:, None])

    def rms(x):
        return float(np.sqrt((x[m] ** 2).mean()))

    print("rms solver", rms(o["solver"]), "applied", rms(o["applied"]))
    print("rms solver - applied", rms(o["solver"] - o["applied"]))
    print("rms solver - PD(end state)", rms(o["solver"] - pd_end))
    print("rms solver - (PD(end) - armature*qdd)", rms(o["solver"] - (pd_end - arm * o["qdd"])))
    r = (o["solver"] - pd_end)[m]
    x = (arm * o["qdd"])[m]
    beta = float((r * x).sum() / (x * x).sum())
    print("beta", beta, "explained", 1 - ((r - beta * x) ** 2).mean() / (r ** 2).mean())
    for j, n in enumerate(o["joint_names"]):
        print(f"{n:28s} solver {np.sqrt((o['solver'][..., j][alive] ** 2).mean()):6.2f}  gap to PD(end) "
              f"{np.sqrt(((o['solver'][..., j] - pd_end[..., j])[alive] ** 2).mean()):6.2f} Nm")


if __name__ == "__main__":
    main()
    simulation_app.close()
