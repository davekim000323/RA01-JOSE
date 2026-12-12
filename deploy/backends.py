"""Robot backends with one interface, MuJoCo for dry runs and unitree_sdk2py for the G1.

``read()`` returns the latest low-level state in SDK joint order.
``command(q_target, kp, kd)`` sets the PD target the low-level loop sends.
``advance(dt)`` lets ``dt`` seconds pass, by integrating physics or by sleeping
to the next tick. ``on_lowstate`` is called for every low-level state (500 Hz on
the G1, every 2 ms of simulated time in MuJoCo) and is where the logger hooks in.
"""

from __future__ import annotations

import re
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .control import compute_pd
from .g1_spec import SDK_JOINT_NAMES, G1DeploySpec


@dataclass
class LowState:
    t: float
    q: np.ndarray
    dq: np.ndarray
    tau_est: np.ndarray
    temp: np.ndarray            # (29, 2), NaN where not reported
    quat: np.ndarray            # wxyz, world_from_imu
    gyro: np.ndarray
    acc: np.ndarray
    keys: int = 0
    stick: np.ndarray = field(default_factory=lambda: np.zeros(4))  # lx, ly, rx, ry
    truth: dict | None = None   # simulator only


REMOTE_KEYS = {"R1": 0, "L1": 1, "start": 2, "select": 3, "R2": 4, "L2": 5, "F1": 6, "F2": 7,
               "A": 8, "B": 9, "X": 10, "Y": 11, "up": 12, "right": 13, "down": 14, "left": 15}


def parse_remote(raw: bytes | list) -> tuple[int, np.ndarray]:
    """Unitree wireless remote block in LowState_.wireless_remote (40 bytes)."""
    b = bytes(bytearray(int(x) & 0xFF for x in raw)) if not isinstance(raw, (bytes, bytearray)) else bytes(raw)
    if len(b) < 24:
        return 0, np.zeros(4)
    keys = struct.unpack("<H", b[2:4])[0]
    lx, rx, ry = struct.unpack("<fff", b[4:16])
    ly = struct.unpack("<f", b[20:24])[0]
    return keys, np.array([lx, ly, rx, ry])


def key_down(keys: int, name: str) -> bool:
    return bool(keys >> REMOTE_KEYS[name] & 1)


class Backend:
    on_lowstate: Callable[[LowState], None] | None = None
    name = "base"

    def read(self) -> LowState: ...
    def command(self, q_target: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None: ...
    def advance(self, dt: float) -> None: ...
    def now(self) -> float: ...
    def close(self) -> None: ...


class MujocoBackend(Backend):
    """Unitree's official G1 MJCF, PD evaluated every physics step like an implicit drive.

    ``gantry`` adds a vertical spring-damper on the pelvis, the MuJoCo stand-in for
    the hanging frame, so a zero-action pipeline test does not fall over.
    """

    name = "mujoco"

    def __init__(self, spec: G1DeploySpec, xml: str | Path, physics_dt: float = 0.001,
                 gantry: bool = False, seed: int = 0, push: tuple[float, float] | None = None,
                 gantry_lift: float = 0.0):
        import mujoco
        self.mj = mujoco
        self.spec = spec
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.m.opt.timestep = physics_dt
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in SDK_JOINT_NAMES]
        if min(jid) < 0:
            raise ValueError("MJCF is missing a G1 joint")
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([self.m.jnt_dofadr[j] for j in jid])
        # actuator for each SDK joint
        act_j = {int(self.m.actuator_trnid[a, 0]): a for a in range(self.m.nu)}
        self.act = np.array([act_j[j] for j in jid])
        self.pelvis = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        # the G1 hangs from a harness on the back of the torso, not from the pelvis
        self.hang = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.s_quat = self._sensor("imu_quat"); self.s_gyro = self._sensor("imu_gyro"); self.s_acc = self._sensor("imu_acc")
        self.gantry = gantry
        self.mass = float(self.m.body_mass.sum())
        self.push = push  # (time s, lateral impulse N s)
        self.q_target = spec.default_pos_sdk.copy()
        self.kp = np.zeros(29); self.kd = np.full(29, 2.0)
        self.d.qpos[2] = 0.79
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[self.qadr] = spec.default_pos_sdk
        mujoco.mj_forward(self.m, self.d)
        self.hang_z = float(self.d.xipos[self.hang, 2]) + gantry_lift
        self.hang_xy = self.d.xipos[self.hang, 0:2].copy()
        self._log_every = max(1, int(round(0.002 / physics_dt)))
        self._k = 0
        self.last_tau = np.zeros(29)

    def _sensor(self, name):
        i = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_SENSOR, name)
        return slice(self.m.sensor_adr[i], self.m.sensor_adr[i] + self.m.sensor_dim[i])

    def now(self) -> float:
        return float(self.d.time)

    def read(self) -> LowState:
        d = self.d
        q, dq = d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy()
        quat = d.sensordata[self.s_quat].copy()
        R = d.xmat[self.pelvis].reshape(3, 3)
        truth = {"lin_vel_b": R.T @ d.qvel[0:3], "ang_vel_b": d.qvel[3:6].copy(),
                 "base_pos": d.qpos[0:3].copy(), "quat": d.qpos[3:7].copy()}
        enc = q + self.rng.normal(0, 2e-4, 29)  # encoder noise, about 0.01 deg
        return LowState(t=float(d.time), q=enc, dq=dq + self.rng.normal(0, 0.02, 29), tau_est=self.last_tau.copy(),
                        temp=np.full((29, 2), np.nan), quat=quat,
                        gyro=d.sensordata[self.s_gyro].copy() + self.rng.normal(0, 0.01, 3),
                        acc=d.sensordata[self.s_acc].copy(), truth=truth)

    def command(self, q_target, kp, kd) -> None:
        self.q_target, self.kp, self.kd = np.asarray(q_target, float), np.asarray(kp, float), np.asarray(kd, float)

    def advance(self, dt: float) -> None:
        n = int(round(dt / self.m.opt.timestep))
        for _ in range(n):
            q, dq = self.d.qpos[self.qadr], self.d.qvel[self.vadr]
            tau = compute_pd(self.spec, self.q_target, q, dq, self.kp, self.kd)
            self.last_tau = tau
            self.d.ctrl[self.act] = tau
            self.d.xfrc_applied[self.pelvis] = 0.0
            self.d.xfrc_applied[self.hang] = 0.0
            if self.gantry:
                hb = self.hang
                z = self.d.xipos[hb, 2]
                R = self.d.xmat[hb].reshape(3, 3)
                vel = np.zeros(6)
                self.mj.mj_objectVelocity(self.m, self.d, self.mj.mjtObj.mjOBJ_BODY, hb, vel, 0)  # world frame, (rot, lin)
                self.d.xfrc_applied[hb, 2] = self.mass * 9.81 + 2000.0 * (self.hang_z - z) - 200.0 * vel[5]
                self.d.xfrc_applied[hb, 0:2] = 500.0 * (self.hang_xy - self.d.xipos[hb, 0:2]) - 100.0 * vel[3:5]
                err = np.cross(R[:, 2], np.array([0.0, 0.0, 1.0]))
                self.d.xfrc_applied[hb, 3:6] = 300.0 * err - 30.0 * vel[0:3]
            if self.push and abs(self.d.time - self.push[0]) < self.m.opt.timestep / 2:
                self.d.xfrc_applied[self.pelvis, 1] += self.push[1] / self.m.opt.timestep
            self.mj.mj_step(self.m, self.d)
            self._k += 1
            if self.on_lowstate and self._k % self._log_every == 0:
                self.on_lowstate(self.read())

    def close(self) -> None:
        pass


class UnitreeBackend(Backend):
    """G1 over DDS with unitree_sdk2py, ``rt/lowstate`` in, ``rt/lowcmd`` out at 500 Hz.

    ``publish=False`` never creates the command publisher, never releases the
    built-in controller and never sends a single command. That is the shadow
    mode for H0 and for logging under Unitree's own controller or on the gantry.
    """

    name = "unitree"

    def __init__(self, spec: G1DeploySpec, iface: str, publish: bool, domain: int = 0):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        self.spec = spec
        self.publish = publish
        self._lock = threading.Lock()
        self._state: LowState | None = None
        self._mode_machine = 0
        ChannelFactoryInitialize(domain, iface)
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)
        self.q_target = spec.default_pos_sdk.copy()
        self.kp = np.zeros(29); self.kd = np.zeros(29)
        self._running = True
        if publish:
            from unitree_sdk2py.core.channel import ChannelPublisher
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
            from unitree_sdk2py.utils.crc import CRC
            self._release_builtin_controller()
            self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            self.pub.Init()
            self.cmd = unitree_hg_msg_dds__LowCmd_()
            self.crc = CRC()
            self._tx = threading.Thread(target=self._send_loop, daemon=True)
            self._tx.start()

    def _release_builtin_controller(self) -> None:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        for _ in range(10):
            status, result = msc.CheckMode()
            if not result or not result.get("name"):
                return
            msc.ReleaseMode()
            time.sleep(1.0)
        raise RuntimeError("could not release the built-in controller")

    def _on_state(self, msg) -> None:
        t = time.perf_counter()
        ms = msg.motor_state
        q = np.array([ms[i].q for i in range(29)]); dq = np.array([ms[i].dq for i in range(29)])
        tau = np.array([ms[i].tau_est for i in range(29)])
        temp = np.array([list(ms[i].temperature)[:2] for i in range(29)], dtype=float)
        imu = msg.imu_state
        keys, stick = parse_remote(msg.wireless_remote)
        st = LowState(t=t, q=q, dq=dq, tau_est=tau, temp=temp, quat=np.array(imu.quaternion, float),
                      gyro=np.array(imu.gyroscope, float), acc=np.array(imu.accelerometer, float), keys=keys, stick=stick)
        with self._lock:
            self._state = st
            self._mode_machine = msg.mode_machine
        if self.on_lowstate:
            self.on_lowstate(st)

    def _send_loop(self) -> None:
        period, nxt = 0.002, time.perf_counter()
        while self._running:
            with self._lock:
                qt, kp, kd, mm = self.q_target.copy(), self.kp.copy(), self.kd.copy(), self._mode_machine
            c = self.cmd
            c.mode_pr = 0  # pitch/roll ankle mode, matches the URDF joints
            c.mode_machine = mm
            for i in range(29):
                c.motor_cmd[i].mode = 1
                c.motor_cmd[i].q = float(qt[i]); c.motor_cmd[i].dq = 0.0
                c.motor_cmd[i].kp = float(kp[i]); c.motor_cmd[i].kd = float(kd[i]); c.motor_cmd[i].tau = 0.0
            c.crc = self.crc.Crc(c)
            self.pub.Write(c)
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def now(self) -> float:
        return time.perf_counter()

    def read(self) -> LowState:
        for _ in range(500):
            with self._lock:
                if self._state is not None:
                    return self._state
            time.sleep(0.002)
        raise RuntimeError("no rt/lowstate received in 1 s, check the network interface")

    def command(self, q_target, kp, kd) -> None:
        if not self.publish:
            return
        with self._lock:
            self.q_target, self.kp, self.kd = np.asarray(q_target, float), np.asarray(kp, float), np.asarray(kd, float)

    def advance(self, dt: float) -> None:
        if not hasattr(self, "_next"):
            self._next = time.perf_counter()
        self._next += dt
        lag = time.perf_counter() - self._next
        if lag > 0:
            if lag > dt:  # fell behind by more than a tick, resynchronize
                self._next = time.perf_counter()
            return
        time.sleep(-lag)

    def close(self) -> None:
        self._running = False
