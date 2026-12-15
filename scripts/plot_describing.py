"""Fig 10: describing function N(a, w0) of the trained controllers vs amplitude a.

Gain |N| (top) and phase arg N (bottom) for X = a cos(w0 t). Horizontal references:
the LQG compensator k_LQG(i w0) (optimal for small, noisy signals) and the full-state
transient-optimal law of the N -> infinity OA problem, N_tr = (-K1 + i K2) e^{-i beta}
(K from runs/oa_transient_bound.json, Im z' read off as the quarter-period delayed X).

    python scripts/plot_describing.py      # -> figs/fig10_describing.png
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_overview import C, INK, INK2, GRID  # noqa: E402

M = json.loads(Path("runs/mechanism_e.json").read_text())["describing_w0"]
K = json.loads(Path("runs/oa_transient_bound.json").read_text())["best_lin_K"]
BETAS = ["0", "0.5", "0.75"]
TITLE = {"0": "β = 0", "0.5": "β = π/2", "0.75": "β = 3π/4"}

fig, ax = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
for j, b in enumerate(BETAS):
    D = M[b]
    amps = np.array(D["amps"])
    beta = float(b) * math.pi
    n_lqg = complex(*D["k_lqg_w0"])
    n_tr = complex(-K[0], K[1]) * complex(math.cos(beta), -math.sin(beta))
    series = [(f"trans_beta{b}", "neural, trained on transient (seed 0)", C[2], "-", "o"),
              (f"linh2L_beta{b}", "linear + tanh, trained on transient", C[1], "-", "s")]
    loc = Path(f"runs/describing_local_beta{b}.json")
    if loc.exists():  # seed 1 and the stationary-trained net, computed in this checkout
        L = json.loads(loc.read_text())
        iw = int(np.argmin(np.abs(np.array(L["omegas"]) - 1.0)))
        la = np.array(L["amps"])
        for c in L["controllers"]:
            z = np.array(c["N_re"][iw]) + 1j * np.array(c["N_im"][iw])
            if c["name"].startswith("trans_s1"):
                lab, col, ls = "neural, trained on transient (seed 1)", C[2], ":"
            else:
                lab, col, ls = "neural, trained on stationary objective (≈ LQG)", C[0], "-"
            ax[0, j].plot(la, abs(z), color=col, ls=ls, lw=2, label=lab)
            ax[1, j].plot(la, np.degrees(np.angle(z)), color=col, ls=ls, lw=2)
    for key, lab, col, ls, mk in series:
        z = np.array([complex(*p) for p in D["N"][key]])
        ax[0, j].plot(amps, abs(z), color=col, ls=ls, lw=2, marker=mk, ms=4, label=lab)
        ax[1, j].plot(amps, np.degrees(np.angle(z)), color=col, ls=ls, lw=2, marker=mk, ms=4)
    bl = Path("runs/blend_results.json")
    if bl.exists():  # the 21-parameter two-regime linear blend (controllers.BlendedLinear)
        Bd = json.loads(bl.read_text())["runs"][b]["N_w0"]
        z = np.array([complex(*p) for p in Bd["N"]])
        ax[0, j].plot(Bd["amps"], abs(z), color=C[6], ls="--", lw=2, marker="^", ms=4,
                      label="two linear laws blended by amplitude (trained)")
        ax[1, j].plot(Bd["amps"], np.degrees(np.angle(z)), color=C[6], ls="--", lw=2, marker="^", ms=4)
    for val, lab, ls in [(n_lqg, "LQG compensator k_LQG(iω₀)", "--"),
                         (n_tr, "full-state transient optimum (OA, N → ∞)", "-.")]:
        ax[1, j].axhline(np.degrees(np.angle(val)), color=INK2 if ls == "--" else INK, ls=ls, lw=1.2, label=lab)
    ax[0, j].axhline(abs(n_lqg), color=INK2, ls="--", lw=1.2)
    ax[0, j].set_title(TITLE[b], color=INK)
    ax[1, j].set_xscale("log")
    ax[1, j].set_xlabel("amplitude a of X = a cos ω₀t", color=INK)
    for r in range(2):
        ax[r, j].grid(True, color=GRID, lw=0.8)
        ax[r, j].axvspan(0.7, 1.0, color=GRID, alpha=0.6, lw=0)
        for s in ax[r, j].spines.values():
            s.set_color(INK2)
        ax[r, j].tick_params(colors=INK2)
ax[0, 0].set_ylabel("gain |N(a, ω₀)|", color=INK)
ax[1, 0].set_ylabel("phase arg N(a, ω₀)  [deg]", color=INK)
ax[0, 0].text(0.0012, ax[0, 0].get_ylim()[1] * 0.97, "shaded: above the sync start R = 0.7",
              fontsize=8, color=INK2, va="top")
h0, l0 = ax[0, 0].get_legend_handles_labels()
h1, l1 = ax[1, 0].get_legend_handles_labels()
fig.legend(h0 + h1[-2:], l0 + l1[-2:], loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.suptitle("Describing function of trained delayed-feedback controllers: the network interpolates "
             "between the LQG compensator and the full-state transient optimum", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.1, 1, 0.96))
Path("figs").mkdir(exist_ok=True)
fig.savefig("figs/fig10_describing.png", dpi=150)
print("wrote figs/fig10_describing.png")
