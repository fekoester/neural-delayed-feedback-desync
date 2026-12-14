"""fig8: steady state = LQG. Bound vs actuation phase, controller families,
neural controllers trained on the stationary objective, and simulation checks.

Inputs (missing ones are skipped): runs/lqg_bound.json, runs/h2_beta.json,
runs/stat_beta*/log.json, runs/noise_check/{q,r}_N2000.json, runs/ss_rf_beta*.json

    python scripts/plot_steady.py --out figs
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
import h2_opt as H  # noqa: E402
import lqg_bound as LQ  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--old", default=None, help="json {run: {lam, a0, a, taus}} of earlier networks (beta = 0)")
ap.add_argument("--out", default="figs")
a = ap.parse_args()
LAM = a.lam
FAM = [("proportional", "proportional  u = a₀X", "o"), ("rp", "single delay  u = aX(t−τ)", "^"),
       ("pyragas", "Pyragas  u = k[X(t−τ)−X]", "s"), ("linear4", "4-delay linear", "D")]
lq = json.loads(Path("runs/lqg_bound.json").read_text())
h2 = [r for r in json.loads(Path("runs/h2_beta.json").read_text()) if r.get("feasible", True)]
stat = {}
for f in sorted(glob.glob("runs/stat_beta*/log.json")):
    b = float(Path(f).parent.name.replace("stat_beta", ""))
    stat[b] = json.loads(Path(f).read_text())
trans = {}
for f in sorted(glob.glob("runs/trans_beta*/log.json")):
    b = float(Path(f).parent.name.replace("trans_beta", ""))
    trans[b] = json.loads(Path(f).read_text())
old = json.loads(Path(a.old).read_text()) if a.old and Path(a.old).exists() else {}

fig, axs = plt.subplots(2, 2, figsize=(13.5, 10))

# (a) cost vs beta at LAM
ax = axs[0, 0]
rows = [r for r in lq["rows"] if abs(r["lam"] - LAM) < 1e-9]
bb = np.array([r["beta"] for r in rows]) / math.pi
ax.fill_between(bb, [r["J_lqg"] for r in rows], 0.0, color=INK2, alpha=0.08, lw=0)
ax.plot(bb, [r["J_lqg"] for r in rows], color=INK, lw=2, label="LQG bound (any causal controller seeing X)")
ax.plot(bb, [r["J_full"] for r in rows], color=INK2, lw=1, ls="--", label="full-state bound (z observed)")
for i, (k, lab, mk) in enumerate(FAM):
    pts = sorted((r["beta"] / math.pi, r["J"]) for r in h2 if r["kind"] == k and abs(r["lam"] - LAM) < 1e-9)
    if pts:
        ax.plot(*zip(*pts), color=C[i], marker=mk, ms=7, lw=0.8, alpha=0.9, label=lab + " (H2-optimal)")
if stat:
    xs = sorted(stat)
    ax.plot(xs, [stat[b][-1]["h2_J"] for b in xs], color=C[6], marker="*", ms=16, lw=0,
            markeredgecolor="white", label="neural, trained on stationary objective")
for j, (name, v) in enumerate(old.items()):
    if abs(v["lam"] - LAM) < 1e-9:
        hr, hu = H.h2_cost(v["a0"], v["a"], v["taus"])
        ax.plot([0], [hr + LAM * hu], marker="*", ms=14, lw=0, mfc="none", mec=C[6],
                label="neural, earlier training (non-stationary windows)" if j == 0 else None)
        ax.annotate(name, (0, hr + LAM * hu), xytext=(10, 0), textcoords="offset points", fontsize=7,
                    color=INK2, va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.set_ylim(0, 0.6)
ax.set_xlim(-0.02, 1.0)
ax.set_xlabel("actuation phase β / π")
ax.set_ylabel(f"stationary cost  N⟨R²⟩ + {LAM:g} N⟨u²⟩")
ax.set_title(f"(a) steady state: optimal cost per controller class, λ = {LAM:g}", loc="left")
ax.legend(fontsize=7, loc="upper right")

# (b) learning curves
ax = axs[0, 1]
for i, b in enumerate(sorted(stat)):
    L = stat[b]
    ax.plot([r["it"] for r in L], [100 * (r["h2_J"] / r["J_lqg"] - 1) for r in L], color=C[i], lw=1.6,
            label=f"β = {b:g}π")
    ax.annotate(f"{100 * (L[-1]['h2_J'] / L[-1]['J_lqg'] - 1):.1f}%", (L[-1]["it"], 100 * (L[-1]["h2_J"] / L[-1]["J_lqg"] - 1)),
                xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center")
for i, b in enumerate(sorted(stat)):
    if b in trans:
        L = trans[b]
        ax.plot([r["it"] for r in L], [100 * (r["h2_J"] / r["J_lqg"] - 1) for r in L], color=C[i], lw=1.0,
                ls="--", alpha=0.8)
        ax.annotate(f"{100 * (L[-1]['h2_J'] / L[-1]['J_lqg'] - 1):.0f}%",
                    (L[-1]["it"], 100 * (L[-1]["h2_J"] / L[-1]["J_lqg"] - 1)),
                    xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2, va="center")
if trans:
    ax.plot([], [], color=INK2, lw=1.6, label="trained on stationary objective")
    ax.plot([], [], color=INK2, lw=1.0, ls="--", label="trained on transient from sync (T = 200)")
for name, v in old.items():
    if abs(v["lam"] - LAM) < 1e-9:
        hr, hu = H.h2_cost(v["a0"], v["a"], v["taus"])
        g = 100 * ((hr + LAM * hu) / LQ.lqg(LAM, 0.0)["J_lqg"] - 1)
        ax.axhline(g, color=INK2, lw=0.8, ls=":")
        ax.annotate(f"{name}, β = 0 (earlier training)", (0, g), xytext=(3, 3), textcoords="offset points",
                    fontsize=7, color=INK2)
ax.set_yscale("log")
ax.set_xlabel("iteration (64 trajectories × T = 200, full BPTT)")
ax.set_ylabel("excess cost over LQG bound  [%]  (H2 of linearization)")
ax.set_title("(b) learning the stationary optimum: neural delayed feedback vs LQG", loc="left")
ax.legend(fontsize=8)

# (c) theory vs simulation
ax = axs[1, 0]
for tag, col, lab in (("r_N2000", C[0], "i.i.d. random frequencies"), ("q_N2000", C[1], "quantile grid (training default)")):
    f = Path(f"runs/noise_check/{tag}.json")
    if f.exists():
        R = json.loads(f.read_text())["results"]
        ax.errorbar([r["theory_NR2"] for r in R], [r["NR2"] for r in R], yerr=[2 * r["NR2_se"] for r in R], color=col,
                    marker="o", ms=6, lw=0, elinewidth=1, label=f"fixed baselines, {lab}")
for j, f in enumerate(sorted(glob.glob("runs/ss_rf_beta*.json"))):
    d = json.loads(Path(f).read_text())
    beta = d["beta"] * math.pi
    xs, ys, es = [], [], []
    for r in d["results"]:
        th = H.h2_cost(r["a0"], r["a"], r["taus"], beta)[0]
        xs.append(th); ys.append(r["NR2"]); es.append(2 * r["NR2_se"])
    ax.errorbar(xs, ys, yerr=es, color=C[2 + j], marker="D", ms=5, lw=0, elinewidth=1,
                label=f"N = 2000 network, β = {d['beta']:g}π (random freq.)")
lim = [0.05, 1.0]
ax.plot(lim, lim, color=INK2, lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("linear-noise theory  N⟨R²⟩")
ax.set_ylabel("simulation  N⟨R²⟩  (incoherent start, t ∈ [100, 600))")
ax.set_title("(c) the theory is exact for random frequencies (±2 s.e.)", loc="left")
ax.legend(fontsize=7, loc="upper left")

# (d) closed form of the bound for several lambda
ax = axs[1, 1]
lams = sorted({r["lam"] for r in lq["rows"]})
for i, lam in enumerate(lams):
    rr = [r for r in lq["rows"] if r["lam"] == lam]
    b = np.array([r["beta"] for r in rr]) / math.pi
    ax.plot(b, [r["J_lqg"] for r in rr], color=C[i], lw=1.8)
    ax.plot(b, [r["J_full"] for r in rr], color=C[i], lw=0.8, ls="--")
    k = int(np.argmin([r["J_lqg"] for r in rr]))
    ax.plot([b[k]], [rr[k]["J_lqg"]], marker="o", color=C[i], ms=6)
    ax.annotate(f"λ = {lam:g}", (b[-1], rr[-1]["J_lqg"]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                color=INK, va="center")
ax.set_xlim(0, 1.1)
ax.set_xlabel("actuation phase β / π")
ax.set_ylabel("J_LQG  (solid)   /   J_full (dashed)")
ax.set_title("(d) J_LQG = J_full + λ s |K|² sin²(β − β*);  dots: β*", loc="left")
fig.suptitle("Finite-N steady state of the controlled Kuramoto network (N = 2000, K = 2K_c) is an LQG problem",
             fontsize=10.5, x=0.01, ha="left")
fig.tight_layout()
Path(a.out).mkdir(parents=True, exist_ok=True)
fig.savefig(Path(a.out) / "fig8_steady_state_lqg.png")
print("wrote", Path(a.out) / "fig8_steady_state_lqg.png")
