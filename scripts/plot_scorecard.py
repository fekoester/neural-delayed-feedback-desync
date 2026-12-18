"""Results at a glance (figs/fig12_scorecard.png): how close each controller gets to
the relevant optimum, in the three regimes studied.

(a) steady state (known beta): excess of the stationary cost over the LQG bound, from the
    linear-noise (H2) cost of each controller's linearization (runs/h2_beta.json,
    runs/lqg_bound.json, runs/stat_beta*/log.json).
(b) transient from synchrony (known beta): excess of the transient area A over the full-state
    OA bound A* = 1619 (runs/transient3_e_beta*.json, runs/transient2_e_beta*.json,
    runs/blend_results.json, runs/oa_transient_bound.json).
(c) unknown beta: J_T relative to the same certainty-equivalence controller that knows beta,
    over 8 values of beta, N = 2000 Kuramoto (runs/adapt_summary.json).

    python scripts/plot_scorecard.py
"""
import glob
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
rd = lambda f: json.loads((ROOT / f).read_text())  # noqa: E731
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
BETAS = ["0", "0.5", "0.75"]
BCOL = ["#2a6fdb", "#e8743b", "#19a979"]  # one color per beta (panels a, b)
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- (a) steady state
LAM = 0.1
lq = [r for r in rd("runs/lqg_bound.json")["rows"] if abs(r["lam"] - LAM) < 1e-9]
h2 = [r for r in rd("runs/h2_beta.json") if r.get("feasible", True) and abs(r["lam"] - LAM) < 1e-9]


def j_lqg(beta):
    bb = np.array([r["beta"] for r in lq])
    return float(np.interp(beta, bb, [r["J_lqg"] for r in lq]))


ss_rows = [("proportional  u = a₀X", "proportional"), ("Pyragas  u = k[X(t−τ) − X]", "pyragas"),
           ("single delay  u = aX(t−τ)", "rp"), ("linear, 4 delays (optimized)", "linear4")]
ss = {lab: {} for lab, _ in ss_rows}
for lab, kind in ss_rows:
    for b in BETAS:
        r = [x for x in h2 if x["kind"] == kind and abs(x["beta"] / math.pi - float(b)) < 1e-6]
        if r:
            ss[lab][b] = 100 * (r[0]["J"] / j_lqg(float(b) * math.pi) - 1)
lab_nn = "neural delayed feedback (trained)"
ss[lab_nn] = {}
for b in BETAS:
    f = ROOT / f"runs/stat_beta{b}/log.json"
    if f.exists():
        last = json.loads(f.read_text())[-1]
        ss[lab_nn][b] = 100 * (last["h2_J"] / last["J_lqg"] - 1)

# ---------------------------------------------------------------- (b) transient
A_star = rd("runs/oa_transient_bound.json")["A_openloop"]
blend = rd("runs/blend_results.json")["runs"]
tr = {"linear, 4 delays, steady-state optimal": {}, "linear + tanh, trained on transient": {},
      "kick, then hold (2 linear laws, 21 params)": {}, "neural delayed feedback (trained)": {}}
for b in BETAS:
    res = {r["name"]: r["A"] for r in rd(f"runs/transient3_e_beta{b}.json")["results"]}
    tr["linear, 4 delays, steady-state optimal"][b] = res["H2-opt linear4"]
    tr["linear + tanh, trained on transient"][b] = res[f"linh2L_beta{b}"]
    tr["neural delayed feedback (trained)"][b] = res[f"trans_beta{b}"]
    tr["kick, then hold (2 linear laws, 21 params)"][b] = blend[b]["A"]["blend"]
tr = {k: {b: 100 * (v / A_star - 1) for b, v in d.items()} for k, d in tr.items()}

# ---------------------------------------------------------------- (c) unknown beta
S = rd("runs/adapt_summary.json")
ev = S["eval"]
keys = sorted(ev, key=float)
ub_rows = [("one fixed linear law (robust)", "rob_lin"), ("one fixed neural law (robust)", "rob_nd2"),
           ("adaptive GRU (learned)", "adapt_gru_ft_s1"), ("Kalman-filter bank + certainty equiv.", "ce")]
ub = {}
for lab, n in ub_rows:
    ub[lab] = np.array([ev[k][n]["J_T"] / ev[k]["ce_oracle"]["J_T"] for k in keys])

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(wspace=0.95, width_ratios=[1, 1, 1.05]))


def grouped(ax, data, xlabel, title, xmax):
    labs = list(data)
    y = np.arange(len(labs))[::-1]
    h = 0.26
    for j, b in enumerate(BETAS):
        vals = [data[l].get(b, np.nan) for l in labs]
        yy = y + (1 - j) * h
        ax.barh(yy, np.minimum(vals, xmax), height=h * 0.9, color=BCOL[j],
                label=f"β = {b}π" if b != "0" else "β = 0")
        for v, yv in zip(vals, yy):
            if not np.isfinite(v):
                ax.text(xmax * 0.012, yv, "cannot stabilize", va="center", fontsize=7.5, color=MUTED)
            else:
                txt = f"{abs(v):.1f}" if abs(v) < 0.05 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")
                if v > xmax:
                    txt += " →"
                ax.text(min(v, xmax) + xmax * 0.012, yv, txt, va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labs)
    ax.set_xlim(0, xmax * 1.12)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


grouped(axs[0], ss, "excess cost over the LQG bound  [%]",
        "(a) steady state, β known:\n     noise floor vs. best possible", 60)
grouped(axs[1], tr, "excess transient cost over A* = 1619  [%]",
        "(b) desynchronizing from R ≈ 0.7, β known:\n     transient cost vs. optimal full-state control", 32)
axs[1].legend(frameon=False, loc="lower right", fontsize=8.5)

ax = axs[2]
labs = list(ub)
y = np.arange(len(labs))[::-1]
ucol = ["#9ca3af", "#9ca3af", "#945ecf", "#525df4"]
for i, (l, yy) in enumerate(zip(labs, y)):
    v = ub[l]
    ax.scatter(np.clip(v, None, 300), yy + np.linspace(-0.18, 0.18, len(v)), s=18, color=ucol[i], zorder=3, lw=0)
    med = float(np.median(v))
    ax.plot([med, med], [yy - 0.3, yy + 0.3], color=INK, lw=2, zorder=4)
    ax.text(1.02, yy, f"median {med:.1f}×" if med < 10 else f"median {med:.0f}×", va="center", fontsize=8, color=INK,
            transform=ax.get_yaxis_transform())
ax.set_xscale("log")
ax.set_xlim(0.8, 300)
ax.axvline(1, color=INK, lw=0.8, ls="--")
ax.set_yticks(y)
ax.set_yticklabels(labs)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("cost J_T relative to knowing β  (dots: 8 values of β)")
ax.set_title("(c) β unknown to the controller:\n     cost relative to the β-informed controller", loc="left",
             fontsize=10.5, color=INK)
ax.grid(True, axis="x", color=GRID, lw=0.6, which="both")
ax.set_axisbelow(True)

out = ROOT / "figs/fig12_scorecard.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("wrote", out)
for name, d in (("steady", ss), ("transient", tr)):
    for k, v in d.items():
        print(name, k, {b: round(x, 1) for b, x in v.items()})
for k, v in ub.items():
    print("unknown beta", k, np.round(v, 2))
