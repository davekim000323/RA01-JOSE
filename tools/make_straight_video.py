"""Build the official straight-walking video: teacher vs final JOSE at every slope, one file.

Needs the chain-D trajectories (logs/jose_g1/straight/traj/v_{teacher,jose}_<s>.npz)
and the 512-robot JSONs. Renders the slopes in parallel, then concatenates.
"""

import json
import os
import subprocess
import sys

import imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "logs", "jose_g1", "straight")
SLOPES = ["0.1", "0.2", "0.3", "0.4", "0.5"]
OUT = os.path.join(B, "clips", "straight_teacher_vs_jose.mp4")

final = open(os.path.join(B, "final_jose.txt")).read().strip()
prefix = "ft27" if "ft27" in final else "jose80"
name = "JOSE fine-tuned on 27 deg (ft27)" if prefix == "ft27" else "JOSE straight80 (round 79)"
rows = []
for s in SLOPES:
    t = json.load(open(os.path.join(B, f"teacher_slope_{s}.json")))
    j = json.load(open(os.path.join(B, f"{prefix}_slope_{s}.json")))
    rows.append(f"{t['slope_deg']:4.0f} deg   teacher {t['death_rate']:4.1f}%   JOSE {j['death_rate']:4.1f}%")

procs, parts = [], []
for i, s in enumerate(SLOPES):
    part = os.path.join(B, "clips", f"cmp_{s}.mp4")
    parts.append(part)
    cmd = [sys.executable, os.path.join(ROOT, "tools", "render_compare.py"),
           "--teacher-traj", os.path.join(B, "traj", f"v_teacher_{s}.npz"),
           "--jose-traj", os.path.join(B, "traj", f"v_jose_{s}.npz"),
           "--teacher-json", os.path.join(B, f"teacher_slope_{s}.json"),
           "--jose-json", os.path.join(B, f"{prefix}_slope_{s}.json"), part]
    if i == 0:
        cmd += ["--intro", "G1 straight walking: teacher vs JOSE",
                "--intro", f"{name}; same teacher policy, same seed, 512 robots per slope",
                "--intro", "falls per slope (20 s episodes):"] + sum((["--intro", r] for r in rows), [])
    procs.append(subprocess.Popen(cmd))
rc = [p.wait() for p in procs]
if any(rc):
    sys.exit(f"render failed: {rc}")
lst = os.path.join(B, "clips", "concat.txt")
with open(lst, "w") as f:
    f.writelines(f"file '{p.replace(os.sep, '/')}'\n" for p in parts)
subprocess.check_call([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                       "-i", lst, "-c", "copy", OUT])
print("wrote", OUT)
