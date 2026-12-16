"""Table S.31: restricted likelihood (relative to its maximum) and GLS neighbor coefficients across error laws,
from results/vn/error_law_profile.jsonl written by vn_k_error_law.py. Writes results/vn/tab_error_law.tex."""
import json, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "vn")
R = [json.loads(l) for l in open(os.path.join(OUT, "error_law_profile.jsonl"))]
mx = {k: max(r[k]["l"] for r in R) for k in ("x1", "x2")}
order = {"fbm": 0, "exp": 1, "mat32": 2}
R.sort(key=lambda r: (order[r["cell"][0]], -r["cell"][2] if r["cell"][0] == "fbm" else 0, r["cell"][1]))
name = {"fbm": "Family (variogram of the paper)", "exp": "Exponential", "mat32": "Matern 3/2"}
f = lambda v: f"{v:.3f}".replace("-", "$-$")
out, prev = [], None
for r in R:
    fam, a, t = r["cell"]
    if fam != prev:
        if prev: out.append("\\addlinespace")
        out.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{name[fam]}}}}}\\\\"); prev = fam
    lab = f"$H={a:g}$, $\\tau={t:g}$" if fam == "fbm" else f"range {a:g}"
    c = []
    for k in ("x1", "x2"):
        d = r[k]; dl = d["l"] - mx[k]; c += [("0.0" if abs(dl) < .05 else f"{dl:.1f}".replace("-", "$-$")), f(d["b"][1]), f"({d['se'][1]:.3f})"]
    out.append(lab + " & " + " & ".join(c) + "\\\\")
open(os.path.join(OUT, "tab_error_law.tex"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
