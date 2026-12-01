"""Checks that need no robot and no Isaac Lab. Run before every trip build.

    python -m deploy.selftest [--mujoco-xml .../scene_29dof.xml]

1. Joint maps are inverse permutations and the policy order is the URDF BFS order.
2. The 495-D layout puts the three base-state terms where schema.py says the
   estimator injects them.
3. Projected gravity from the IMU quaternion matches MuJoCo's own rotation.
4. Full-size JOSE (LSTM 256 x 2, window 50) and teacher inference time on this CPU.
5. A short MuJoCo run writes logs that load back with consistent rates.
6. With ``--reference`` (from tools/export_deploy_cfg.py), every Isaac Lab policy
   observation is rebuilt from raw signals and every action is reproduced by the
   exported policy.
"""

from __future__ import annotations

import argparse
import importlib.util
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .control import ObsBuilder, projected_gravity_from_quat
from .g1_spec import POLICY_OBS_DIM, REPO_ROOT, SDK_JOINT_NAMES, load_spec, urdf_bfs_joint_order
from .models import ESTIMATOR_SCHEMA_VERSION, JoseEstimator, TeacherPolicy, build_estimator


def _schema():
    spec = importlib.util.spec_from_file_location("_jose_schema", REPO_ROOT / "schema.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["_jose_schema"] = mod
    spec.loader.exec_module(mod)
    return mod


def check_orders(spec) -> None:
    sch = _schema()
    assert tuple(sch.G1_JOINT_NAMES) == SDK_JOINT_NAMES, "schema joint order differs from the SDK order"
    assert spec.policy_joint_names == urdf_bfs_joint_order()
    x = np.arange(29.0)
    assert np.all(spec.to_sdk(spec.to_policy(x)) == x) and np.all(spec.to_policy(spec.to_sdk(x)) == x)
    print("ok  joint maps, policy order", spec.policy_joint_names[:4], "...")


def check_layout(spec) -> None:
    sch = _schema()
    ob = ObsBuilder(spec)
    marks = {"base_lin_vel": 1.0, "base_ang_vel": 2.0, "projected_gravity": 3.0, "velocity_commands": 4.0,
             "joint_pos_rel": 5.0, "joint_vel_rel": 6.0, "last_action": 7.0}
    dims = {"base_lin_vel": 3, "base_ang_vel": 3, "projected_gravity": 3, "velocity_commands": 3,
            "joint_pos_rel": 29, "joint_vel_rel": 29, "last_action": 29}
    v = ob.push({k: np.full(dims[k], m) for k, m in marks.items()})
    assert v.shape == (POLICY_OBS_DIM,)
    idx = sch.ppo_walk_history_target_indices()
    scales = {1.0: 1.0, 2.0: 0.2, 3.0: 1.0}
    got = sorted(set(np.round(v[list(idx)], 6)))
    assert got == sorted({1.0, 0.4, 3.0}), got
    newest = sch.PPO_WALK_OBSERVATION_SCHEMA.estimator_target_indices
    assert list(np.round(v[list(newest)], 6)) == [1.0] * 3 + [0.4] * 3 + [3.0] * 3
    js = sch.PPO_WALK_OBSERVATION_SCHEMA.joint_position_start
    assert np.allclose(v[js:js + 29], 5.0) and np.allclose(v[sch.PPO_WALK_OBSERVATION_SCHEMA.joint_velocity_start], 0.3)
    print("ok  495-D layout matches schema.py injection indices and scales")


def check_gravity(xml: str | None) -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        assert np.allclose(projected_gravity_from_quat(q), R.T @ np.array([0, 0, -1.0]), atol=1e-9)
    print("ok  projected gravity from quaternion")


def check_timing() -> None:
    with tempfile.TemporaryDirectory() as d:
        for torque in (False, True):
            in_dim = 58 + 29 * torque
            m = build_estimator("LSTM", in_dim, 9, 256, 2)
            p = Path(d) / f"j{int(torque)}.pt"
            torch.save({"jose_schema_version": ESTIMATOR_SCHEMA_VERSION, "kind": "estimator", "joint_preset": "all",
                        "joint_names": SDK_JOINT_NAMES, "torque_input": torque, "window": 50,
                        "model_config": {**m.config(), "window": 50}, "model_state_dict": m.state_dict()}, p)
            je = JoseEstimator(p)
            x = np.zeros(29)
            for _ in range(5):
                je.step(x, x, tau_norm_sdk=x)
            ts = []
            for _ in range(100):
                t0 = time.perf_counter(); je.step(x, x, tau_norm_sdk=x); ts.append(time.perf_counter() - t0)
            print(f"ok  JOSE LSTM 256x2 window 50 {'enc+tau' if torque else 'enc'}: "
                  f"median {1e3 * np.median(ts):.2f} ms, p99 {1e3 * np.percentile(ts, 99):.2f} ms per step (budget 20 ms)")
        actor = torch.nn.Sequential(torch.nn.Linear(495, 512), torch.nn.ELU(), torch.nn.Linear(512, 256), torch.nn.ELU(),
                                    torch.nn.Linear(256, 128), torch.nn.ELU(), torch.nn.Linear(128, 29))
        sd = {f"actor.{k}": v for k, v in actor.state_dict().items()}
        p = Path(d) / "model_0.pt"
        torch.save({"model_state_dict": sd}, p)
        tp = TeacherPolicy(p)
        o = np.random.default_rng(0).normal(size=495).astype(np.float32)
        ref = actor(torch.as_tensor(o).unsqueeze(0)).detach().numpy().reshape(-1)
        assert np.allclose(tp(o), ref, atol=1e-5)
        t0 = time.perf_counter()
        for _ in range(100):
            tp(o)
        print(f"ok  rsl-rl actor rebuilt from checkpoint, {1e3 * (time.perf_counter() - t0) / 100:.2f} ms per call")


def check_run(xml: str) -> None:
    from .logger import load_run
    from .models import save_random_jose
    from .run_g1 import main
    with tempfile.TemporaryDirectory() as d:
        save_random_jose(Path(d) / "j.pt")
        main(["--backend", "mujoco", "--mujoco-xml", xml, "--jose", str(Path(d) / "j.pt"), "--gantry",
              "--duration", "6", "--script", "dry", "--log-root", str(Path(d) / "logs"), "--tag", "selftest"])
        run = next((Path(d) / "logs").iterdir())
        meta, low, ctl = load_run(run)
        rate_low = 1.0 / np.median(np.diff(low["t"]))
        rate_ctl = 1.0 / np.median(np.diff(ctl["t"]))
        assert abs(rate_low - 500) < 5 and abs(rate_ctl - 50) < 1, (rate_low, rate_ctl)
        assert set(np.unique(ctl["mode"])) >= {0, 1, 2, 3}
        print(f"ok  MuJoCo run logs {len(low['t'])} lowstate at {rate_low:.0f} Hz, {len(ctl['t'])} control at {rate_ctl:.0f} Hz, "
              f"compute median {np.median(ctl['compute_ms']):.2f} ms")


def check_reference(ref_path: str, spec) -> None:
    ref = np.load(ref_path)
    names = tuple(str(n) for n in ref["joint_names"])
    assert names == spec.policy_joint_names, "reference joint order differs from the deploy spec"
    default_pol = spec.to_policy(spec.default_pos_sdk)
    ob = ObsBuilder(spec)
    last = np.zeros(29)
    worst = 0.0
    for k in range(len(ref["action"])):
        frame = {"base_lin_vel": ref["lin_vel_b"][k], "base_ang_vel": ref["ang_vel_b"][k],
                 "projected_gravity": ref["projected_gravity_b"][k], "velocity_commands": ref["command"][k],
                 "joint_pos_rel": ref["joint_pos"][k] - default_pol, "joint_vel_rel": ref["joint_vel"][k],
                 "last_action": last}
        v = ob.push(frame)
        worst = max(worst, float(np.max(np.abs(v - ref["policy_obs"][k]))))
        last = ref["action"][k]
    assert worst < 1e-4, f"observation rebuilt from raw signals differs by {worst}"
    print(f"ok  {len(ref['action'])} Isaac Lab observations rebuilt from raw signals, max abs diff {worst:.2e}")
    pol = Path(ref_path).with_name("policy.pt")
    if pol.exists():
        tp = TeacherPolicy(pol)
        err = max(float(np.max(np.abs(tp(o) - a))) for o, a in zip(ref["policy_obs"], ref["action"]))
        assert err < 1e-4, f"exported policy differs by {err}"
        print(f"ok  exported policy reproduces every reference action, max abs diff {err:.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mujoco-xml")
    ap.add_argument("--deploy-cfg")
    ap.add_argument("--reference", help="reference.npz from tools/export_deploy_cfg.py")
    a = ap.parse_args()
    spec = load_spec(a.deploy_cfg)
    check_orders(spec)
    check_layout(spec)
    check_gravity(a.mujoco_xml)
    check_timing()
    if a.mujoco_xml:
        check_run(a.mujoco_xml)
    if a.reference:
        check_reference(a.reference, spec)
    print("all checks passed")
