"""Collect tools/blend_probe.py JSONs into one CSV (teacher-probe columns + arm, round, alpha, grav_err_deg)."""
import csv, glob, json, sys

out = sys.argv[1] if len(sys.argv) > 1 else "logs/jose_g1/blend_probe/blend_probe.csv"
rows = []
for p in sorted(glob.glob("logs/jose_g1/blend_probe/blend_*_s*.json")):
    d = json.load(open(p))
    for r in d["rows"]:
        rows.append([round(d["slope_deg"], 1), "action" if r["student"] else "state", "blend", r["alpha"], r["robots"],
                     r["deaths"], round(r["death_rate"], 2), round(r["episode_length_mean"], 1), r["arm"], r["round"],
                     r["alpha"], "" if r["grav_err_deg"] is None else round(r["grav_err_deg"], 2), d["commands"]])
rows.sort(key=lambda x: (x[12], x[8], x[9], x[10], x[0]))
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["slope_deg", "channel", "kind", "size", "robots", "deaths", "death_pct", "episode_length_mean",
                "arm", "round", "alpha", "grav_err_deg", "commands"])
    w.writerows(rows)
print(len(rows), "rows ->", out)
