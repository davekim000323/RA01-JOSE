"""Pick the final straight JOSE: the 27-degree fine-tune if it lowers 27-degree deaths without raising any other slope by more than 1 point."""
import json, os, sys
base = "logs/jose_g1/straight"
ft = "logs/jose_g1/estimators/ft27_r79_enc_act_tau_solver_seed42/best_estimator.pt"
old = "logs/jose_g1/estimators/straight80_enc_act_tau_solver_seed42/best_estimator.pt"
def deaths(prefix, s):
    p = f"{base}/{prefix}_slope_{s}.json"
    return json.load(open(p))["death_rate"] if os.path.exists(p) else None
ok = os.path.exists(ft)
for s in ("0.1", "0.2", "0.3", "0.4"):
    a, b = deaths("ft27", s), deaths("jose80", s)
    ok = ok and a is not None and b is not None and a <= b + 1.0
a, b = deaths("ft27", "0.5"), deaths("jose80", "0.5")
ok = ok and a is not None and b is not None and a < b
print(ft if ok else old)
