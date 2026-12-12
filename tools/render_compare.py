"""Side-by-side teacher vs JOSE stick-figure clip for one slope (CPU only).

Top row: teacher with true state. Bottom row: same teacher driven by the JOSE
estimate. Both runs use the same seed, so robot r starts at the same spot with
the same command in both rows. The header carries the 512-robot evaluation
numbers (deaths, forward speed over command) from the eval_straight.py JSONs.

    python tools/render_compare.py --teacher-traj t.npz --jose-traj j.npz \
        --teacher-json t.json --jose-json j.json out.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_traj as rt  # noqa: E402  (sets the matplotlib backend and ffmpeg path)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402


def summary(path):
    d = json.load(open(path))
    ratios = [f["ratio"] for f in d["facing"].values() if f.get("ratio")]
    n = d["num_envs"]
    return int(round(d["death_rate"] * n / 100.0)), n, d["death_rate"], 100.0 * float(np.mean(ratios)) if ratios else float("nan")


def card(writer, fig, lines, seconds, fps):
    fig.clf()
    fig.patch.set_facecolor("white")
    y = 0.8
    for i, line in enumerate(lines):
        fig.text(0.5, y, line, ha="center", va="center", fontsize=22 if i == 0 else 14,
                 weight="bold" if i == 0 else "normal", family="monospace" if i > 1 else None)
        y -= 0.12 if i == 0 else 0.07
    for _ in range(int(seconds * fps)):
        writer.grab_frame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-traj", required=True)
    ap.add_argument("--jose-traj", required=True)
    ap.add_argument("--teacher-json", required=True)
    ap.add_argument("--jose-json", required=True)
    ap.add_argument("out")
    ap.add_argument("--robots", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--window", type=float, default=1.1)
    ap.add_argument("--seconds", type=float, default=None, help="Clip length (default: whole episode)")
    ap.add_argument("--intro", action="append", default=[], help="Title card lines shown first (repeatable)")
    args = ap.parse_args()

    runs = []
    for label, tp, jp, colour in (("teacher (true state)", args.teacher_traj, args.teacher_json, "tab:blue"),
                                  ("JOSE (estimated state)", args.jose_traj, args.jose_json, "tab:green")):
        d = np.load(tp, allow_pickle=False)
        runs.append(dict(label=label, d=d, pos=d["pos"], colour=colour, stats=summary(jp),
                         died=d["died"], length=d["length"]))
    d0 = runs[0]["d"]
    names = [str(n) for n in d0["body_names"]]
    idx = {n: i for i, n in enumerate(names)}
    chains = [[idx[n] for n in c if n in idx] for c in rt.CHAINS]
    dt = float(d0["dt"])
    deg = math.degrees(math.atan(float(d0["slope"])))
    x0, y0, res, h = rt.heightmap(d0["verts"])
    T = min(r["pos"].shape[0] for r in runs)
    if args.seconds:
        T = min(T, int(args.seconds / dt))
    stride = max(1, int(round(1.0 / (args.fps * dt))))
    robots = [r for r in args.robots if r < min(x["pos"].shape[1] for x in runs)]
    cmd = d0["cmd_vx"]

    k = len(robots)
    fig = plt.figure(figsize=(4.2 * k, 8.6), dpi=100)
    writer = FFMpegWriter(fps=args.fps, bitrate=3000)
    with writer.saving(fig, args.out, dpi=100):
        if args.intro:
            card(writer, fig, args.intro, 3.0, args.fps)
        fig.clf()
        axes = [[fig.add_subplot(2, k, row * k + i + 1, projection="3d") for i in range(k)] for row in range(2)]
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.88, wspace=0, hspace=0.12)
        title = fig.text(0.5, 0.975, "", ha="center", va="top", fontsize=14)
        headers = [fig.text(0.01, 0.905 - row * 0.47, "", fontsize=12, color=run["colour"], weight="bold")
                   for row, run in enumerate(runs)]
        for t in range(0, T, stride):
            for row, run in enumerate(runs):
                for ax, r in zip(axes[row], robots):
                    ax.cla()
                    # after a fall the env resets that robot: freeze on its last pose
                    fell = bool(run["died"][r]) and t >= int(run["length"][r]) - 1
                    tt = min(t, int(run["length"][r]) - 1) if bool(run["died"][r]) else t
                    pos = run["pos"]
                    c = pos[tt, r, idx["pelvis"]]
                    w = args.window
                    i0 = max(0, int((c[0] - w - x0) / res)); i1 = min(h.shape[0], int((c[0] + w - x0) / res) + 1)
                    j0 = max(0, int((c[1] - w - y0) / res)); j1 = min(h.shape[1], int((c[1] + w - y0) / res) + 1)
                    Z = h[i0:max(i0, i1), j0:max(j0, j1)]
                    X, Y = np.meshgrid(x0 + res * (i0 + np.arange(Z.shape[0])),
                                       y0 + res * (j0 + np.arange(Z.shape[1])), indexing="ij")
                    if Z.size > 1 and min(Z.shape) > 1 and np.isfinite(Z).any():
                        ax.plot_surface(X, Y, Z, rstride=2, cstride=2, cmap="Greys", vmin=np.nanmin(Z) - 1.5,
                                        vmax=np.nanmax(Z) + 0.5, linewidth=0.1, edgecolor=(0.4, 0.4, 0.4, 0.3),
                                        alpha=0.9)
                    colour = "tab:red" if fell else run["colour"]
                    for chain in chains:
                        p = pos[tt, r, chain]
                        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=colour, lw=3, solid_capstyle="round")
                    tail = pos[max(0, tt - 100):tt + 1, r, idx["pelvis"]]
                    ax.plot(tail[:, 0], tail[:, 1], tail[:, 2] - 0.75, color="tab:orange", lw=1.5)
                    ax.set_xlim(c[0] - w, c[0] + w); ax.set_ylim(c[1] - w, c[1] + w)
                    ax.set_zlim(c[2] - w + 0.25, c[2] + w + 0.25)
                    ax.set_box_aspect((1, 1, 1), zoom=1.5)
                    ax.view_init(elev=18, azim=-60 + 0.05 * t)
                    ax.set_axis_off()
                    if fell:
                        ax.set_title(f"robot {r}: FELL at {tt * dt:.1f} s", fontsize=10, color="tab:red")
                    else:
                        n = min(tt, 25)
                        v = (pos[tt, r, idx["pelvis"], :2] - pos[tt - n, r, idx["pelvis"], :2]) / (dt * n) if n else 0
                        spd = float(np.linalg.norm(v)) if n else 0.0
                        ax.set_title(f"robot {r}  cmd {cmd[r]:.2f}  speed {spd:.2f} m/s", fontsize=10)
                de, ne, rate, ratio = run["stats"]
                headers[row].set_text(f"{run['label']}:  {de}/{ne} fell ({rate:.1f}%),  "
                                      f"forward speed {ratio:.0f}% of command")
            title.set_text(f"G1 straight walking on a {deg:.0f} deg slope   t = {t * dt:5.1f} s")
            writer.grab_frame()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
