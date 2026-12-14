"""Steady-state picture from long-horizon simulations + H2 theory.

Inputs: runs/eval_long_beta0.json (scripts/eval_long.py), runs/h2_beta.json
(scripts/h2_opt.py), optionally runs/eval_long_beta0.5.json.

    python scripts/plot_longrun.py --out figs
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_overview import C, INK, INK2  # noqa: E402
import h2_opt as H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--long0", default="runs/eval_long_beta0.json")
ap.add_argument("--long_half", default="runs/eval_long_beta0.5.json")
ap.add_argument("--h2", default="runs/h2_beta.json")
ap.add_argument("--lqg", default="runs/lqg_bound.json")
ap.add_argument("--out", default="figs")
a = ap.parse_args()
T0 = 2 * math.pi
L0 = json.loads(Path(a.long0).read_text())
h2 = [r for r in json.loads(Path(a.h2).read_text()) if r.get("feasible", True)]
LH = json.loads(Path(a.long_half).read_text()) if Path(a.long_half).exists() else None
FAM = {"proportional": (C[0], "o", "proportional u = a₀X(t)"),
       "rp": (C[2], "^", "single delay u = aX(t-τ)"),
       "pyragas": (C[1], "s", "Pyragas u = k[X(t-τ) - X(t)]"),
       "linear4": (C[6], "D", "4-delay linear"),
       "neural": (C[7], "*", "neural (trained)")}


def label(r):
    if r["controller"] == "neural":
        return Path(r["run"]).name
    if r["kind"] in ("proportional_fixed",):
        return f"u = {r['a0']:.0f}X"
    if r["kind"] == "pyragas_fixed":
        return f"Pyragas k={r['a'][0]:g}, τ={r['taus'][0] / T0:.2g}T₀"
    return f"{r['kind']} λ={r['lam']:g}"


def theory(r, beta=0.0):
    return H.h2_cost(r["a0"], r["a"], r["taus"], beta)


fig, axs = plt.subplots(2, 2, figsize=(13.5, 10))

# (a) drift of N<R^2> with time after synchrony
ax = axs[0, 0]
pick = [r for r in L0["results"] if r["controller"] == "neural" and Path(r["run"]).name in ("kur_n2000", "ss_lam0.03")]
pick += [r for r in L0["results"] if r.get("kind") in ("pyragas_fixed",)]
pick += [r for r in L0["results"] if r.get("kind") == "proportional_fixed" and abs(r["a0"] + 4) < 1e-9]
for i, r in enumerate(pick):
    w = [x for x in r["windows"] if x[0] >= 100]
    mid = [0.5 * (lo + hi) for lo, hi, _ in w]
    ax.semilogy(mid, [v for *_, v in w], marker="o", ms=3, color=C[i % 8], label=label(r))
    th = theory(r)[0]
    ax.axhline(th, color=C[i % 8], ls=":", lw=0.9)
ax.set_xlabel("time after control onset (from synchrony)")
ax.set_ylabel("N⟨R²⟩ in window")
ax.set_title("(a) finite-N fluctuations build up for ~10³ time units\n(dotted: H2 linear-noise theory)", loc="left")
ax.legend(fontsize=7)

# (b) theory vs simulation (last window)
ax = axs[0, 1]
for r in L0["results"]:
    th = theory(r)[0]
    kind = "neural" if r["controller"] == "neural" else r["kind"].replace("_fixed", "")
    col, mk, _ = FAM.get(kind, (INK2, "x", kind))
    ax.errorbar(th, r["NR2"], yerr=r["NR2_se"], color=col, marker=mk, ms=6 if mk != "*" else 11, lw=0, elinewidth=1)
lim = [0.08, 1.2]
ax.plot(lim, lim, color=INK2, lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("H2 theory  N⟨R²⟩"); ax.set_ylabel("simulation  N⟨R²⟩,  t∈[1500, 2500)")
ax.set_title("(b) stationary linear-noise theory vs long simulation (β = 0)", loc="left")
for k, (col, mk, lab) in FAM.items():
    ax.plot([], [], color=col, marker=mk, lw=0, label=lab)
ax.legend(fontsize=7, loc="upper left")

# (c) Pareto plane at beta = 0 (simulation) with theory curves
ax = axs[1, 0]
g = np.linspace(0.6, 7, 60)
pc = [H.h2_cost(-x, [], []) for x in g]
ax.plot([p[1] for p in pc], [p[0] for p in pc], color=FAM["proportional"][0], lw=1, alpha=0.7,
        label="theory: proportional, gain sweep")
for r in L0["results"]:
    kind = "neural" if r["controller"] == "neural" else r["kind"].replace("_fixed", "")
    if r["NR2"] > 1.5:
        continue
    col, mk, _ = FAM.get(kind, (INK2, "x", kind))
    ax.errorbar(r["Nu2"], r["NR2"], xerr=r["Nu2_se"], yerr=r["NR2_se"], color=col, marker=mk,
                ms=6 if mk != "*" else 12, lw=0, elinewidth=1)
    if kind == "neural":
        ax.annotate(Path(r["run"]).name, (r["Nu2"], r["NR2"]), textcoords="offset points", xytext=(5, 3),
                    fontsize=6.5, color=col)
for k, (col, mk, lab) in FAM.items():
    ax.plot([], [], color=col, marker=mk, lw=0, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("N⟨u²⟩"); ax.set_ylabel("N⟨R²⟩")
ax.set_title("(c) quasi-stationary cost plane, β = 0 (t∈[1500, 2500))", loc="left")
ax.legend(fontsize=7, loc="upper right")

# (d) best achievable N<R^2> + lam N<u^2> vs actuation phase (theory), lam = 0.1
ax = axs[1, 1]
if Path(a.lqg).exists():
    Lq = [r for r in json.loads(Path(a.lqg).read_text())["rows"] if abs(r["lam"] - 0.1) < 1e-9]
    bb = [r["beta"] / math.pi for r in Lq]
    ax.plot(bb, [r["J_lqg"] for r in Lq], color=INK, lw=1.6, label="LQG optimum (any causal controller seeing X)")
    ax.plot(bb, [r["J_full"] for r in Lq], color=INK2, lw=1, ls="--", label="full-state bound (z observed)")
for k, (col, mk, lab) in FAM.items():
    if k == "neural":
        continue
    pts = sorted([(r["beta"] / math.pi, r["J"]) for r in h2 if r["kind"] == k and abs(r["lam"] - 0.1) < 1e-9])
    if pts:
        ax.plot(*zip(*pts), color=col, marker=mk, label=lab)
if LH:
    for r in LH["results"]:
        if r["controller"] == "neural":
            lam = r.get("lam", 0.1)
            ax.plot([0.5], [r["NR2"] + lam * r["Nu2"]], color=FAM["neural"][0], marker="*", ms=13,
                    label="neural, trained at β=π/2 (sim)")
for r in L0["results"]:
    if r["controller"] == "neural" and Path(r["run"]).name == "kur_n2000":
        ax.plot([0.0], [r["NR2"] + 0.1 * r["Nu2"]], color=FAM["neural"][0], marker="*", ms=13, alpha=0.6,
                label="neural kur_n2000, β=0 (sim)")
ax.set_yscale("log")
ax.set_xlabel("actuation phase β / π   (H_u = u e^{iβ})")
ax.set_ylabel("optimal J = N⟨R²⟩ + 0.1 N⟨u²⟩ (theory)")
ax.set_title("(d) what delays buy: optimal cost per controller family vs β", loc="left")
ax.legend(fontsize=7)
fig.suptitle("Finite-N steady state (N = 2000 Kuramoto): long simulations and H2 theory",
             fontsize=10.5, x=0.01, ha="left")
fig.tight_layout()
Path(a.out).mkdir(parents=True, exist_ok=True)
fig.savefig(Path(a.out) / "fig7_steady_state_longrun.png")
print("wrote", Path(a.out) / "fig7_steady_state_longrun.png")
