"""Summary figure of a finite-N training run from its exported JSON
(scripts/export_run.py -> export.json) and head-to-head comparison
(scripts/eval_compare.py -> compare.json).

    python scripts/plot_run_summary.py runs/kur_n2000 --out figs \
        --bad-iters 115 125 --lam 0.1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_overview import C, INK, INK2  # noqa: E402  (also applies the shared rcParams)

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--out", default="figs")
ap.add_argument("--bad-iters", type=float, nargs=2, default=None)
ap.add_argument("--lam", type=float, default=0.1)
a = ap.parse_args()
run, out = Path(a.run), Path(a.out)
ex = json.loads((run / "export.json").read_text())
cmp_ = json.loads((run / "compare.json").read_text()) if (run / "compare.json").exists() else None
log, N = ex["log"], (cmp_ or {}).get("N")
it = np.array([r["it"] for r in log])
T0 = 2 * np.pi

fig, axs = plt.subplots(2, 3, figsize=(14.5, 7.4))


def shade_bad(ax):
    if a.bad_iters:
        ax.axvspan(*a.bad_iters, color=C[7], alpha=0.12, lw=0)


ax = axs[0, 0]
shade_bad(ax)
ax.semilogy(it, [r["R2"] for r in log], color=C[0], label="⟨R²⟩")
ax.semilogy(it, [r["u2"] for r in log], color=C[1], label="⟨u²⟩")
ax.semilogy(it, [r["L"] for r in log], color=INK, lw=1, label=f"loss ⟨R²⟩+{a.lam:g}⟨u²⟩")
ax.set_xlabel("iteration")
ax.set_title("(a) training objective (T=100 episodes from sync)", loc="left")
ax.legend(fontsize=7.5)
if a.bad_iters:
    ax.text(np.mean(a.bad_iters), 0.3, "bad-grad\nits", ha="center", fontsize=7, color=C[7])

ax = axs[0, 1]
shade_bad(ax)
taus = np.array([r["taus"] for r in log])
for i in range(taus.shape[1]):
    ax.plot(it, taus[:, i], color=C[i], label=f"τ{i + 1}")
for f, s in [(0.25, "T₀/4"), (0.5, "T₀/2"), (0.75, "3T₀/4"), (1.0, "T₀")]:
    ax.axhline(f * T0, color=INK2, ls=":", lw=0.8)
    ax.text(it[-1], f * T0, s, ha="right", va="bottom", fontsize=7.5, color=INK2)
ax.set_xlabel("iteration"); ax.set_ylabel("delay")
ax.set_title("(b) learned delays", loc="left")
ax.legend(fontsize=7.5, ncol=4, loc="center left", bbox_to_anchor=(0.0, 0.57))

ax = axs[0, 2]
shade_bad(ax)
av = np.array([r["a"] for r in log])
ax.plot(it, [r["a0"] for r in log], color=INK, label="a₀ on X(t)")
for i in range(av.shape[1]):
    ax.plot(it, av[:, i], color=C[i], label=f"a{i + 1} on X(t-τ{i + 1})")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("iteration")
ax.set_title("(c) Jacobian at R=0: u ≈ a₀X + Σ aᵢX(t-τᵢ)", loc="left")
ax.legend(fontsize=7)

ax = axs[1, 0]
shade_bad(ax)
ab = np.array([r["oa_abscissa"] for r in log])
ax.plot(it, ab, color=C[6], label="neural (linearized)")
pys = [r for r in (cmp_ or {}).get("results", []) if r["controller"] == "pyragas"]
if pys:
    best = min(pys, key=lambda r: r["NR2"])
    ax.axhline(best["oa_abscissa"], color=C[1], ls="--", lw=1.2,
               label=f"best Pyragas (k={best['gain']:g}, τ={best['tau'] / T0:.2g}T₀)")
ax.axhline(0, color=INK, lw=1)
ax.axhline(log[0].get("oa_abscissa_free", 0.05), color=INK2, ls=":", lw=0.8)
ax.set_xlabel("iteration"); ax.set_ylabel("max Re λ")
ax.set_title("(d) OA spectral abscissa (decay rate of the transient)", loc="left")
ax.legend(fontsize=7.5, loc="center right")

ax = axs[1, 1]
t = np.array(ex["t"])
for b, R in enumerate(ex["R"]):
    ax.semilogy(t, np.maximum(R, 1e-5), color=C[b], lw=0.8, alpha=0.7)
ax.semilogy(t, ex["R_mean"], color=INK, lw=1.4, label="mean over 64 states")
lam_ = -log[-1]["oa_abscissa"]
tt = np.linspace(0, 30, 50)
ax.semilogy(tt, ex["R_mean"][0] * np.exp(-lam_ * tt), color=C[6], ls="--", lw=1.2,
            label=f"OA linear rate e^(-{lam_:.2f}t)")
if N:
    ax.axhline(1 / np.sqrt(N), color=INK2, ls=":", lw=1)
    ax.text(t[-1], 1 / np.sqrt(N), "1/√N (random phases)", ha="right", va="bottom",
            fontsize=7.5, color=INK2)
ax.axvspan(t[-1] / 2, t[-1] + 4, color=INK2, alpha=0.06, lw=0)
ax.text(0.75 * t[-1], 2e-4, "steady-state average window", ha="center", fontsize=7.5, color=INK2)
ax.set_ylim(1e-4, 1.2)
ax.set_xlabel("t (control switched on at t=0)"); ax.set_ylabel("R(t)")
ax.set_title(f"(e) evaluation, N={N}: R from 0.71 to finite-N floor", loc="left")
ax.legend(fontsize=7.5, loc="upper center")

ax = axs[1, 2]
if cmp_:
    res = cmp_["results"]
    by_tau = {}
    for r in pys:
        by_tau.setdefault(r["tau"], []).append(r)
    mk = ["o", "s", "^"]
    offscale = []
    for j, (tau, rs) in enumerate(sorted(by_tau.items(), reverse=True)):
        rs = sorted(rs, key=lambda r: r["gain"])
        off = [r for r in rs if r["NR2"] > 0.3]
        rs = [r for r in rs if r["NR2"] <= 0.3]
        x, y = [r["Nu2"] for r in rs], [r["NR2"] for r in rs]
        ax.semilogx(x, y, color=C[1 + j], marker=mk[j], ms=5, lw=1,
                    label=f"Pyragas τ={tau / T0:.2g}T₀")
        for r in rs:
            ax.annotate(f"k={r['gain']:g}", (r["Nu2"], r["NR2"]), textcoords="offset points",
                        xytext=(4, -10 if j else 4), fontsize=6.5, color=C[1 + j])
        if off:
            offscale.append(f"τ={tau / T0:.2g}T₀, k≥{off[0]['gain']:g}: "
                            f"{off[0]['NR2']:.2g}…{off[-1]['NR2']:.3g}")
    for name, col, m in [("neural", C[0], "*"), ("neural_linearized", C[6], "x")]:
        r = next(r for r in res if r["controller"] == name)
        ax.errorbar(r["Nu2"], r["NR2"], xerr=r["Nu2_se"], yerr=r["NR2_se"], color=col, marker=m,
                    ms=11 if m == "*" else 8, lw=0, elinewidth=1,
                    label=name.replace("_", " ") + f": N⟨R²⟩={r['NR2']:.3f}")
    xx = np.logspace(-2.5, 1, 100)
    for J in []:
        yy = J - a.lam * xx
        ok = yy > 0
        ax.semilogx(xx[ok], yy[ok], color=INK2, lw=0.6, ls=":")
    ax.set_xlim(7e-3, 0.6); ax.set_ylim(0.07, 0.235)
    for J in [0.11, 0.13, 0.15, 0.17, 0.19, 0.21]:
        ax.semilogx(xx, J - a.lam * xx, color=INK2, lw=0.6, ls=":")
    if offscale:
        ax.text(0.02, 0.10, "off scale: " + "\n".join(offscale), transform=ax.transAxes,
                ha="left", fontsize=6.5, color=C[1])
    ax.set_xlabel("N⟨u²⟩  (control power)"); ax.set_ylabel("N⟨R²⟩  (residual synchrony)")
    ax.set_title(f"(f) steady state, same 64 states, t∈[{cmp_['eval_T'] / 2:g},{cmp_['eval_T']:g}]",
                 loc="left")
    ax.legend(fontsize=7, loc="upper right")
    ax.text(0.02, 0.03, f"dotted: iso-cost J = N⟨R²⟩ + {a.lam:g}·N⟨u²⟩ (λ of training)",
            transform=ax.transAxes, ha="left", fontsize=7, color=INK2)
fig.suptitle(f"Neural delayed feedback on a finite Kuramoto population (run '{run.name}')",
             fontsize=10.5, x=0.01, ha="left")
fig.tight_layout()
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / f"fig5_summary_{run.name}.png")
print("wrote", out / f"fig5_summary_{run.name}.png")
