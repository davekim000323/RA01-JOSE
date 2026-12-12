"""Held-out round-0 residuals of a saved JOSE checkpoint, measured on a teacher rollout dump.

The straight80 run predates the round-0 residual logging, so its round-0 fit
(estimator_round_0.pt, before any DAgger data) is evaluated here on a fresh
teacher rollout from tools/probe_teacher.py --dump, which it never trained on.
Only steps with a full window inside one episode are used.

    python tools/round0_residuals_from_dump.py ckpt.pt dump.npz out_prefix
"""

import json
import sys

import numpy as np
import torch

from jose.estimator.pipeline import load_estimator

ckpt, dump, out = sys.argv[1:4]
est, payload = load_estimator(ckpt, "cpu")
est.eval()
W = int(payload["window"])
d = np.load(dump)
frames = d["frames"].astype(np.float32)  # (E, T, 122): q, qd, gyro, grav, tau, act
targets = d["targets"].astype(np.float32)
ep = d["episode_id"]
cols = list(range(0, 58))
if payload.get("imu_input"):
    cols += list(range(58, 64))
if payload.get("torque_input"):
    cols += list(range(64, 93))
if payload.get("action_input"):
    cols += list(range(93, 122))
x = frames[..., cols]
assert x.shape[-1] == payload["model_config"]["input_dim"], (x.shape, payload["model_config"]["input_dim"])
E, T, _ = x.shape
res, used = [], 0
with torch.no_grad():
    for e in range(E):
        ok = np.array([t >= W - 1 and ep[e, t] == ep[e, t - W + 1] for t in range(T)])
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            continue
        win = np.stack([x[e, t - W + 1:t + 1] for t in idx])
        inp = torch.from_numpy(win if payload["model_config"]["type"].upper() != "MLP" else win[:, -1])
        pred = est.predict(inp).numpy()
        res.append(pred - targets[e, idx])
        used += len(idx)
r = np.concatenate(res)
names = list(d["target_names"])
np.savez_compressed(out + "_residuals.npz", residuals=r.astype(np.float32), channel_names=np.array(names))
rep = {"checkpoint": ckpt, "dump": dump, "window": W, "steps_used": int(used),
       "channel_rmse": dict(zip(names, np.sqrt((r ** 2).mean(0)).round(5).tolist())),
       "channel_bias": dict(zip(names, r.mean(0).round(5).tolist()))}
json.dump(rep, open(out + ".json", "w"), indent=2)
print(json.dumps(rep, indent=2))
