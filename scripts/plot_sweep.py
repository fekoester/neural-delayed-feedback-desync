"""Steady-state lambda sweep: neural controllers vs the Pyragas (k, tau) grid,
all scored on the same synchronized evaluation states.

Inputs (per run dir runs/ss_lam*): export.json (scripts/export_run.py) and
compare.json (scripts/eval_compare.py --bank-run runs/kur_n2000 --no-pyragas);
Pyragas grids: runs/kur_n2000/{compare,pyragas_grid,pyragas_grid2}.json.

    python scripts/plot_sweep.py --runs runs/ss_lam* --out figs
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_overview import C, INK, INK2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--ref", default="runs/kur_n2000")
ap.add_argument("--out", default="figs")
a = ap.parse_args()
T0 = 2 * np.pi
ref = Path(a.ref)

py = []
for f in ["compare.json", "pyragas_grid.json", "pyragas_grid2.json"]:
    if (ref / f).exists():
        py += [r for r in json.loads((ref / f).read_text())["results"] if r["controller"] == "pyragas"]
old = next(r for r in json.loads((ref / "compare.json").read_text())["results"]
           if r["controller"] == "neural")


def front(pts):
    """lower-left Pareto envelope of (u, R) points"""
    out, best = [], np.inf
    for p in sorted(pts, key=lambda r: (r["Nu2"], r["NR2"])):
        if p["NR2"] < best:
            best = p["NR2"]
            out.append(p)
    return out


runs = []
for r in sorted(a.runs, key=lambda s: float(Path(s).name.split("lam")[1])):
    r = Path(r)
    if not (r / "export.json").exists():
        continue
    ex = json.loads((r / "export.json").read_text())
    cmp_ = json.loads((r / "compare.json").read_text()) if (r / "compare.json").exists() else None
    runs.append(dict(lam=float(r.name.split("lam")[1]), ex=ex, cmp=cmp_))

fig, axs = plt.subplots(2, 2, figsize=(12.5, 9))
ax = axs[0, 0]
ok = [p for p in py if p["NR2"] < 0.4]
ax.scatter([p["Nu2"] for p in ok], [p["NR2"] for p in ok], s=9, color=INK2, alpha=0.35, lw=0,
           label="Pyragas grid (k, τ)")
fr = front(ok)
ax.plot([p["Nu2"] for p in fr], [p["NR2"] for p in fr], color=INK2, lw=1.2,
        label="Pyragas Pareto front")
ax.errorbar(old["Nu2"], old["NR2"], yerr=old["NR2_se"], color=C[7], marker="D", ms=6, lw=0,
            elinewidth=1, label="neural, transient-trained (kur_n2000)")
for i, rn in enumerate(runs):
    if not rn["cmp"]:
        continue
    r = next(x for x in rn["cmp"]["results"] if x["controller"] == "neural")
    ax.errorbar(r["Nu2"], r["NR2"], xerr=r["Nu2_se"], yerr=r["NR2_se"], color=C[i], marker="*",
                ms=12, lw=0, elinewidth=1, label=f"neural, steady-state λ={rn['lam']:g}")
    lam = rn["lam"]
    xx = np.logspace(-2.3, 0.3, 50)
    ax.plot(xx, r["NR2"] + lam * (r["Nu2"] - xx), color=C[i], lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xlim(8e-3, 1.0); ax.set_ylim(0.06, 0.25)
ax.set_xlabel("N⟨u²⟩"); ax.set_ylabel("N⟨R²⟩")
ax.set_title("(a) steady state on the same 64 sync states, t∈[200,400]", loc="left")
ax.legend(fontsize=7, loc="upper right")
ax.text(0.02, 0.02, "dotted: each run's own iso-cost line N⟨R²⟩ + λN⟨u²⟩", transform=ax.transAxes,
        fontsize=7, color=INK2)

ax = axs[0, 1]
for i, rn in enumerate(runs):
    lg = rn["ex"]["log"]
    it = np.array([e["it"] for e in lg])
    L = np.array([e["R2"] + rn["lam"] * e["u2"] for e in lg])
    k = 5
    Ls = np.convolve(L, np.ones(k) / k, mode="valid") if len(L) > k else L
    ax.plot(it[:len(Ls)] + (k // 2 if len(L) > k else 0), Ls / L[0], color=C[i], label=f"λ={rn['lam']:g}")
ax.axhline(1, color=INK2, lw=0.8)
ax.set_xlabel("iteration"); ax.set_ylabel("training cost / cost at Pyragas init")
ax.set_title("(b) training cost relative to the Pyragas start (running mean)", loc="left")
ax.legend(fontsize=7.5)

ax = axs[1, 0]
for i, rn in enumerate(runs):
    e = rn["ex"]["log"][-1]
    ts = [0.0] + list(e["taus"])
    cs = [e["a0"]] + list(e["a"])
    off = (i - (len(runs) - 1) / 2) * 0.06
    ax.vlines(np.array(ts) / T0 + off, 0, cs, color=C[i], lw=2.2)
    ax.plot(np.array(ts) / T0 + off, cs, "o", color=C[i], ms=4, label=f"λ={rn['lam']:g}")
ax.axhline(0, color=INK2, lw=0.8)
ax.vlines([0, 0.5], 0, [-1.5, 1.5], color=INK2, lw=6, alpha=0.25, label="Pyragas init (k=1.5, T₀/2)")
ax.set_xlabel("delay τ / T₀"); ax.set_ylabel("gain on X(t - τ)")
ax.set_title("(c) learned linear kernel at R=0: u ≈ Σ aᵢ X(t - τᵢ)", loc="left")
ax.legend(fontsize=7)

ax = axs[1, 1]
for i, rn in enumerate(runs):
    lg = rn["ex"]["log"]
    ax.plot([e["it"] for e in lg], [e["oa_abscissa"] for e in lg], color=C[i], label=f"λ={rn['lam']:g}")
best = min(py, key=lambda r: r["NR2"])
ax.axhline(best["oa_abscissa"], color=INK2, ls="--", lw=1,
           label=f"best-R² Pyragas (k={best['gain']:g}, τ={best['tau'] / T0:.2g}T₀)")
ax.axhline(0, color=INK, lw=1)
ax.set_xlabel("iteration"); ax.set_ylabel("max Re λ (OA linearization)")
ax.set_title("(d) decay rate of the linearized closed loop", loc="left")
ax.legend(fontsize=7)
fig.suptitle("Steady-state objective, N=2000 Kuramoto: does learned delayed feedback beat Pyragas?",
             fontsize=10.5, x=0.01, ha="left")
fig.tight_layout()
Path(a.out).mkdir(parents=True, exist_ok=True)
fig.savefig(Path(a.out) / "fig6_steady_state_sweep.png")
print("wrote", Path(a.out) / "fig6_steady_state_sweep.png")
