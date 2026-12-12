"""Render a G1 stick-figure clip from an eval_straight.py --traj file (CPU only).

Isaac's camera renderer crashes on this machine, so the demo clips are drawn
offline from the recorded body positions and the terrain mesh.

    python tools/render_traj.py traj.npz out.mp4 --robots 0 1 2
"""

from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
try:
    import imageio_ffmpeg

    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    pass
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

CHAINS = [
    ["pelvis", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link",
     "left_ankle_pitch_link", "left_ankle_roll_link"],
    ["pelvis", "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link",
     "right_ankle_pitch_link", "right_ankle_roll_link"],
    ["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link", "head_link"],
    ["torso_link", "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
     "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link", "left_rubber_hand"],
    ["torso_link", "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
     "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link", "right_rubber_hand"],
]


def heightmap(verts: np.ndarray, res: float = 0.1):
    x0, y0 = verts[:, 0].min(), verts[:, 1].min()
    ix = np.round((verts[:, 0] - x0) / res).astype(int)
    iy = np.round((verts[:, 1] - y0) / res).astype(int)
    h = np.full((ix.max() + 1, iy.max() + 1), np.nan)
    order = np.argsort(verts[:, 2])  # keep the highest vertex per cell
    h[ix[order], iy[order]] = verts[order, 2]
    # fill holes with neighbours
    for _ in range(3):
        nan = np.isnan(h)
        if not nan.any():
            break
        pad = np.pad(h, 1, mode="edge")
        nb = np.nanmean(np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]]), axis=0)
        h[nan] = nb[nan]
    return x0, y0, res, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj")
    ap.add_argument("out")
    ap.add_argument("--robots", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--window", type=float, default=3.0, help="Half-width of the terrain patch (m)")
    args = ap.parse_args()

    d = np.load(args.traj, allow_pickle=False)
    pos = d["pos"]  # (T, k, B, 3)
    names = [str(n) for n in d["body_names"]]
    idx = {n: i for i, n in enumerate(names)}
    chains = [[idx[n] for n in c if n in idx] for c in CHAINS]
    dt = float(d["dt"])
    slope = float(d["slope"])
    deg = math.degrees(math.atan(slope))
    x0, y0, res, h = heightmap(d["verts"])
    stride = max(1, int(round(1.0 / (args.fps * dt))))
    frames = range(0, pos.shape[0], stride)
    robots = [r for r in args.robots if r < pos.shape[1]]
    cmd = d["cmd_vx"]

    fig = plt.figure(figsize=(6.0 * len(robots), 6.0), dpi=100)
    axes = [fig.add_subplot(1, len(robots), i + 1, projection="3d") for i in range(len(robots))]
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.92, wspace=0)
    writer = FFMpegWriter(fps=args.fps, bitrate=2400)
    with writer.saving(fig, args.out, dpi=100):
        for t in frames:
            for ax, r in zip(axes, robots):
                ax.cla()
                c = pos[t, r, idx["pelvis"]]
                w = args.window
                i0 = max(0, int((c[0] - w - x0) / res)); i1 = min(h.shape[0], int((c[0] + w - x0) / res) + 1)
                j0 = max(0, int((c[1] - w - y0) / res)); j1 = min(h.shape[1], int((c[1] + w - y0) / res) + 1)
                gx = x0 + res * np.arange(i0, i1)
                gy = y0 + res * np.arange(j0, j1)
                X, Y = np.meshgrid(gx, gy, indexing="ij")
                Z = h[i0:i1, j0:j1]
                ax.plot_surface(X, Y, Z, rstride=2, cstride=2, cmap="Greys", vmin=Z.min() - 1.5, vmax=Z.max() + 0.5,
                                linewidth=0.1, edgecolor=(0.4, 0.4, 0.4, 0.3), alpha=0.9, shade=True)
                for chain in chains:
                    p = pos[t, r, chain]
                    ax.plot(p[:, 0], p[:, 1], p[:, 2], color="tab:blue", lw=3, solid_capstyle="round")
                tail = pos[max(0, t - 100):t + 1, r, idx["pelvis"]]
                ax.plot(tail[:, 0], tail[:, 1], tail[:, 2] - 0.75, color="tab:orange", lw=1.5)
                ax.set_xlim(c[0] - w, c[0] + w); ax.set_ylim(c[1] - w, c[1] + w)
                ax.set_zlim(c[2] - w + 0.4, c[2] + w + 0.4)
                ax.set_box_aspect((1, 1, 1), zoom=1.5)
                ax.view_init(elev=18, azim=-60 + 0.05 * t)
                ax.set_axis_off()
                if t > 0:
                    v = (pos[t, r, idx["pelvis"], :2] - pos[max(0, t - 25), r, idx["pelvis"], :2]) / (dt * min(t, 25))
                    spd = float(np.linalg.norm(v))
                else:
                    spd = 0.0
                ax.set_title(f"robot {r}  cmd {cmd[r]:.2f} m/s  ground speed {spd:.2f} m/s", fontsize=10)
            fig.suptitle(f"G1 teacher, straight command, {deg:.0f} deg slope   t = {t * dt:5.1f} s", fontsize=12)
            writer.grab_frame()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
