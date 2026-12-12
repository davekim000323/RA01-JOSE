# G1 deploy, shadow logging and drive calibration

Runs on the robot computer or a laptop on the G1's network. Needs Python 3.10+, `numpy`, `torch` (CPU is enough), `mujoco` and, for the real robot, [`unitree_sdk2py`](https://github.com/unitreerobotics/unitree_sdk2_python). It does not import Isaac Lab or the `jose` package.

| File | Purpose |
|---|---|
| `g1_spec.py` | Joint orders (SDK and Isaac Lab policy order), default pose, PD gains, effort limits, action scale, observation layout, all copied from the training configs |
| `models.py` | Teacher loader (TorchScript export or raw rsl-rl checkpoint) and the streaming JOSE estimator with the training input contract |
| `control.py` | 495-D observation builder with switchable sources (IMU, JOSE, ground truth), watchdog, PD law |
| `backends.py` | MuJoCo backend (Unitree's MJCF, harness on the torso) and the unitree_sdk2py backend (`rt/lowstate` in, `rt/lowcmd` out at 500 Hz) |
| `logger.py` | Chunked NPZ logs, every lowstate (500 Hz) plus every control step (50 Hz) |
| `run_g1.py` | Passive shadow mode and closed-loop policy mode |
| `calib_excite.py` | Drive-to-torque calibration routine on the gantry |
| `collision.py` | Self-collision checks for every calibration target |
| `selftest.py` | Checks that need neither robot nor Isaac Lab |
| `../tools/export_deploy_cfg.py` | Run once per teacher in Isaac Lab, writes `deploy_cfg.json`, `policy.pt` and `reference.npz` |

## Before the trip, on the Isaac Lab PC

```
python tools/export_deploy_cfg.py --task Isaac-G1-PPO-Walk-SteepSlope-JOSE-v0 --headless \
    --checkpoint logs/rsl_rl/isaac_g1_ppo_walk_steepslope_jose_v0/2026-11-25_14-48-30/model_6998.pt \
    --out deploy_bundle/steep
python -m deploy.selftest --deploy-cfg deploy_bundle/steep/deploy_cfg.json \
    --reference deploy_bundle/steep/reference.npz --mujoco-xml <unitree_mujoco>/unitree_robots/g1/scene_29dof.xml
```

The reference check rebuilds every Isaac Lab observation from raw joint and base signals and must match to 1e-4, then checks that `policy.pt` reproduces every action. If it fails, do not take the bundle to the robot. Copy the JOSE checkpoints (`logs/jose_g1/estimators/.../*.pt`) into the bundle.

## On the robot, in this order

1. **Passive shadow, nothing is sent (H0).** Unitree's own controller or the gantry holds the robot.
   ```
   python -m deploy.run_g1 --backend unitree --iface <nic> --mode passive \
       --teacher deploy_bundle/steep/policy.pt --jose deploy_bundle/steep/jose_enc.pt \
       --deploy-cfg deploy_bundle/steep/deploy_cfg.json --tag h0_flat
   ```
   Check in the log that lowstate arrives at 500 Hz, `compute_ms` stays under 10 ms, and `jose_tilt_err` is small on flat ground.
2. **Calibration on the gantry (about 42 minutes plus the warm repeat).**
   ```
   python -m deploy.calib_excite --backend unitree --iface <nic> \
       --mujoco-xml <unitree_mujoco>/unitree_robots/g1/scene_29dof.xml --blocks sweep,mass,fourier,bar,press,chirp
   ```
   Every target is checked for self-collision against the MJCF before it is sent. The torque guard freezes and then damps at 60% of any effort limit. Prompts tell the operator when to strap the mass, clamp the bar and raise the plate. Log the load cell or scale on its own clock and tap it twice at each prompt.
3. **Closed loop on the gantry, then on the ground (H1).** IMU attitude, JOSE linear velocity.
   ```
   python -m deploy.run_g1 --backend unitree --iface <nic> --mode policy \
       --teacher deploy_bundle/steep/policy.pt --jose deploy_bundle/steep/jose_enc.pt \
       --deploy-cfg deploy_bundle/steep/deploy_cfg.json --tag h1
   ```
   Remote. `start` ramps to the default pose, `R1` starts the policy, `L1+A` hands attitude to JOSE, `L1+X` returns it to the IMU, `L1+Y` toggles the linear velocity source, `L2+B` is a latched damping stop. The watchdog returns attitude to the IMU if JOSE and the IMU disagree by more than 15 degrees for 0.1 s, and damps on IMU tilt above 50 degrees, joint speed above 25 rad/s or a lowstate older than 20 ms.

## Dry runs without the robot

```
python -m deploy.selftest --mujoco-xml <unitree_mujoco>/unitree_robots/g1/scene_29dof.xml
python -m deploy.run_g1 --backend mujoco --mujoco-xml .../scene_29dof.xml --jose <ckpt> --teacher <policy.pt> --script dry --duration 14
python -m deploy.calib_excite --backend mujoco --mujoco-xml .../scene_29dof.xml --auto
```

The MuJoCo dry run of the calibration found three problems that would have reached the robot. At the default pose, shoulder roll inward of about -0.1 rad drives the forearm into the torso and pelvis, so arm sweeps start from 0.5 rad of abduction and every joint sweeps only through its collision-free interval. Hanging from the torso harness, waist roll and pitch carry the pelvis and both legs, which the policy's waist gains cannot hold, so calibration uses waist gains of 200 and caps waist and hip travel. Time-compressed dry runs exceed the joint speed guard, so the Fourier blocks must be dry-run at real speed.

## Not verified yet

- Joint order and observation layout against a live Isaac Lab env. `export_deploy_cfg.py` plus `selftest --reference` does this, it has not been run.
- The unitree_sdk2py backend has not touched a robot. Field names follow the `unitree_hg` IDL (`motor_state[i].q, dq, tau_est, temperature`, `imu_state.quaternion` as wxyz, `wireless_remote`) and the G1 low-level examples (`mode_pr = 0`, `mode_machine` echoed from lowstate, CRC on every command, motion switcher released before the first command). Check them against the SDK version on the robot before the first closed-loop run.
- With a real teacher, the MuJoCo closed-loop walk. The dry runs here use a zero-action stub because no teacher checkpoint is in this repository.
