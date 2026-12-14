"""fig9: the transient from synchrony. N = 2000 Kuramoto, i.i.d. Lorentzian
frequencies, 32 synchronized starts (R ~ 0.7), lambda = 0.1.

Inputs: runs/transient2_{l,e}_beta{0,0.5,0.75}.json (eval_transient.py).

    python scripts/plot_transient.py --out figs
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_overview import C, INK, INK2  # noqa: E402
import lqg_bound as LQ  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="runs/transient2")
ap.add_argument("--out", default="figs")
a = ap.parse_args()

BETAS = [0.0, 0.5, 0.75]
# controller class -> (label, color, linestyle, marker)
CLS = {
    "h2_linear4": ("linear, 4 delays, steady-state optimal (H₂)", INK2, "--", "D"),
    "h2_proportional": ("proportional, steady-state optimal", "#999999", ":", "o"),
    "stat": ("neural, trained on stationary objective", C[0], "-", "*"),
    "lintrans": ("linear + tanh, trained on transient (cold start)", C[3], "-", "s"),
    "linh2": ("linear + tanh, trained on transient (from H₂ optimum)", C[1], "-", "s"),
    "trans": ("neural, trained on transient", C[2], "-", "*"),
}


def cls_of(r):
    n = r["name"]
    if n.startswith("H2-opt"):
        return r["kind"]
    for k in ("lintrans", "linh2", "trans_s1", "trans", "stat"):
        if n.startswith(k):
            return "trans" if k == "trans_s1" else k
    return None


data = {}
for b in BETAS:
    rows = []
    for f in sorted(glob.glob(f"{a.prefix}_*_beta{b:g}.json")):
        rows += json.loads(Path(f).read_text())["results"]
    seen, uniq = set(), []
    for r in rows:  # H2 optima are evaluated on both machines; keep one copy
        if r["name"] not in seen:
            seen.add(r["name"])
            uniq.append(r)
    data[b] = uniq

fig, axs = plt.subplots(2, 2, figsize=(13.5, 10))
for i, b in enumerate(BETAS):
    ax = axs.flat[i]
    for r in data[b]:
        k = cls_of(r)
        if k not in CLS or k == "h2_proportional":
            continue
        lab, col, ls, _ = CLS[k]
        t, y = np.array(r["t"]), np.array(r["NR2_curve"])
        sel = t <= 12
        seed1 = r["name"].startswith("trans_s1")
        ax.plot(t[sel], y[sel], color=col, ls=":" if seed1 else ls, lw=1.6 if not seed1 else 1.2,
                label=None if seed1 else lab)
    fl = LQ.lqg(0.1, b * math.pi)
    ax.axhline(10, color=INK2, lw=0.6, ls=":")
    ax.annotate("N⟨R²⟩ = 10  (R ≈ 0.07)", (12, 10), xytext=(-3, 3), textcoords="offset points",
                ha="right", fontsize=7, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 2e3)
    ax.set_xlim(0, 12)
    ax.set_xlabel("time after control onset (natural period T₀ = 2π)")
    ax.set_ylabel("N⟨R²⟩  (mean over 32 starts)")
    ax.set_title(f"({'abc'[i]}) β = {b:g}π: desynchronizing from R ≈ 0.7", loc="left")
    if i == 0:
        ax.legend(fontsize=7, loc="upper right")

# (d) transient area per controller class and beta, relative to the N -> infinity bound;
# error bars are paired (same 32 starts) relative to the neural transient controller
ax = axs[1, 1]
bnd = json.loads(Path("runs/oa_transient_bound.json").read_text())
Astar = bnd["A_openloop"]
order = ["h2_proportional", "h2_linear4", "stat", "lintrans", "linh2", "trans"]
for j, k in enumerate(order):
    lab, col, _, mk = CLS[k]
    for i, b in enumerate(BETAS):
        ref = next((np.array(r["A_traj"]) for r in data[b] if r["name"] == f"trans_beta{b:g}"), None)
        for r in data[b]:
            if cls_of(r) != k:
                continue
            seed1 = r["name"].startswith("trans_s1")
            d = np.array(r["A_traj"]) - ref
            se = d.std(ddof=1) / math.sqrt(len(d))
            x = i + (j - 2.5) * 0.13 + (0.05 if seed1 else 0)
            ax.errorbar(x, 100 * (r["A"] / Astar - 1), yerr=200 * se / Astar, color=col, marker=mk,
                        ms=11 if mk == "*" else 6, mfc="white" if seed1 else col, lw=0, elinewidth=1.2,
                        label=lab if (i == 0 and not seed1) else None)
ax.axhline(0, color=INK, lw=1.2)
ax.annotate(f"A* = {Astar:.0f}: optimum over all full-state controllers, N → ∞ (OA), any β",
            (-0.45, 0), xytext=(0, -11), textcoords="offset points", fontsize=7, color=INK)
lin = 100 * (bnd["A_best_lin_sat"] / Astar - 1)
ax.axhline(lin, color=INK2, lw=0.8, ls="--")
ax.annotate("best saturated linear full-state feedback (OA)", (-0.45, lin), xytext=(0, 4),
            textcoords="offset points", fontsize=7, color=INK2)
ax.set_xticks(range(len(BETAS)), [f"β = {b:g}π" for b in BETAS])
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(-3.5, 34)
ax.set_ylabel("transient cost above the bound,  100 (A / A* − 1)  [%]")
ax.set_title("(d) A = ∫(ℓ − ℓ_floor) dt, ℓ = N R² + 0.1 N u²  (bars: ±2 paired s.e.; hollow: 2nd seed)",
             loc="left", fontsize=10)
ax.legend(fontsize=7, loc="upper right")
fig.suptitle("Transient from synchrony, N = 2000 Kuramoto, i.i.d. frequencies, λ = 0.1, |u| ≤ 2 for the trained controllers",
             x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout()
Path(a.out).mkdir(exist_ok=True)
fig.savefig(Path(a.out) / "fig9_transient.png", dpi=160)
print("wrote", Path(a.out) / "fig9_transient.png")
