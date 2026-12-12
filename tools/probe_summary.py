"""Aggregate all JOSE probe runs (blend probe, teacher tolerance, round-0 fit, final evals) into one master CSV.

Pure CPU, zero GPU usage. Run anytime to refresh ``logs/jose_g1/probe_master.csv`` and print the current summary.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "logs" / "jose_g1"
BLEND_DIR = BASE / "blend_probe"
STRAIGHT_DIR = BASE / "straight"
EST_DIR = BASE / "estimators"
OUT_CSV = BASE / "probe_master.csv"

# Map blend arm names to (estimator_dir_name, final_eval_prefix)
ARM_META = {
    "jose_solver": ("straight80_enc_act_tau_solver_seed42", "jose80"),
    "jose_pdnow": ("straight40_enc_act_tau_pdnow_seed42", "pd40"),
    "jose_notau": ("straight40_enc_act_notorque_seed42", "notau40"),
    "stu80_cmd": ("stu80_cmd_straight_enc_act_tau_solver_seed42", "stu80_cmd"),
    "stuall80_cmd": ("stuall80_cmd_straight_enc_act_tau_solver_imu_seed42", "stuall80_cmd"),
}


def load_round0_rmse(est_name: str) -> float | None:
    p = EST_DIR / est_name / "round0_fit.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get("best_validation_mse")


def load_final_eval(prefix: str, slope_str: str) -> dict:
    p = STRAIGHT_DIR / f"{prefix}_slope_{slope_str}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    rows_out: list[dict] = []
    if not BLEND_DIR.exists():
        print(f"No blend_probe directory at {BLEND_DIR}")
        return

    for path in sorted(BLEND_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        slope_ratio = data["slope_ratio"]
        slope_str = f"{slope_ratio:.1f}"
        slope_deg = round(float(data["slope_deg"]), 2)
        commands = data.get("commands", "straight")

        by_key: dict[tuple[str, int], list[dict]] = {}
        for r in data.get("rows", []):
            by_key.setdefault((r["arm"], int(r["round"])), []).append(r)

        for (arm, rnd), group in sorted(by_key.items()):
            group = sorted(group, key=lambda x: x["alpha"])
            alphas = {round(float(x["alpha"]), 2): x for x in group}
            max_steps = float(data.get("steps", 1000))
            rho_len = sum(x["episode_length_mean"] / max_steps for x in group) / len(group)
            rho_surv = sum(1.0 - x["death_rate"] / 100.0 for x in group) / len(group)
            # Critical blend alpha*: largest alpha with death_rate <= 10%
            passed = [float(x["alpha"]) for x in group if x["death_rate"] <= 10.0]
            alpha_star = max(passed) if passed else 0.0

            est_name, eval_pref = ARM_META.get(arm, ("", ""))
            final = load_final_eval(eval_pref, slope_str) if eval_pref else {}
            r0_mse = load_round0_rmse(est_name) if est_name else None

            rows_out.append({
                "source_file": path.name,
                "commands": commands,
                "slope_ratio": slope_ratio,
                "slope_deg": slope_deg,
                "arm": arm,
                "is_student": bool(group[0].get("student", False)),
                "probe_round": rnd,
                "len_a025": round(alphas[0.25]["episode_length_mean"] / max_steps, 4) if 0.25 in alphas else None,
                "len_a050": round(alphas[0.50]["episode_length_mean"] / max_steps, 4) if 0.50 in alphas else None,
                "len_a075": round(alphas[0.75]["episode_length_mean"] / max_steps, 4) if 0.75 in alphas else None,
                "len_a100": round(alphas[1.00]["episode_length_mean"] / max_steps, 4) if 1.00 in alphas else None,
                "rho_len": round(rho_len, 4),
                "rho_surv": round(rho_surv, 4),
                "alpha_star_10pct": alpha_star,
                "grav_a050_deg": round(alphas[0.50]["grav_err_deg"], 3) if (0.50 in alphas and alphas[0.50].get("grav_err_deg") is not None) else None,
                "grav_a100_deg": round(alphas[1.00]["grav_err_deg"], 3) if (1.00 in alphas and alphas[1.00].get("grav_err_deg") is not None) else None,
                "round0_val_mse": round(r0_mse, 6) if r0_mse is not None else None,
                "final_death_rate": round(final["death_rate"], 3) if "death_rate" in final else None,
                "final_tilt_deg": round(final["tilt_error_deg_mean"], 3) if final.get("tilt_error_deg_mean") is not None else None,
                "final_vxy_err": round(final["track_vxy_err"], 4) if "track_vxy_err" in final else None,
            })

    if not rows_out:
        print("No probe rows found.")
        return

    fields = list(rows_out[0].keys())
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)

    print(f"Wrote {len(rows_out)} rows to {OUT_CSV}")
    r0_rows = [r for r in rows_out if r["probe_round"] == 0]
    print(f"\nRound-0 summary ({len(r0_rows)} rows):")
    print(f"{'slope':>6} {'arm':>14} | {'rho_len':>7} {'rho_surv':>8} {'a*':>4} | {'final_death%':>12} {'final_tilt':>10}")
    for r in r0_rows:
        fd = f"{r['final_death_rate']:.1f}%" if r["final_death_rate"] is not None else "pending"
        ft = f"{r['final_tilt_deg']:.2f}°" if r["final_tilt_deg"] is not None else "—"
        print(f"{r['slope_deg']:5.1f}° {r['arm']:>14} | {r['rho_len']:7.3f} {r['rho_surv']:8.3f} {r['alpha_star_10pct']:4.2f} | {fd:>12} {ft:>10}")


if __name__ == "__main__":
    main()
