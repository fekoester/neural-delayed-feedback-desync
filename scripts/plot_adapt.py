"""Figure 11: beta adaptation.  Reads runs/adapt_summary.json and runs/robust_lti*.json.

(a) Robust LTI: worst-case closed-loop abscissa of the best fixed 4-delay law vs interval width W.
(b) Time-averaged cost J_T (N = 2000 Kuramoto, 32 sync starts, T = 300) vs beta.
(c) Steady-state floor vs beta: adaptive GRU against the LQG bound.
(d) Effective GRU gain at w0 in the complex plane, colored by beta, with k_LQG(beta).
(e) beta jumps by pi at t = 100: N R^2 and arg k_eff.
"""
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "runs/adapt_summary.json").read_text())
C = ["#2a6fdb", "#e8743b", "#19a979", "#945ecf", "#ed4a7b", "#525df4", "#6b7280", "#bf399e"]
LS = {"ce_oracle": "--"}
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})

fig = plt.figure(figsize=(12, 7.2))
gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.3)

# (a) robust LTI
ax = fig.add_subplot(gs[0, 0])
pts = {}
for f in ["runs/robust_lti.json", "runs/robust_lti_refine.json"]:
    for r in json.loads((ROOT / f).read_text())["results"]:
        pts[r["width"]] = r["alpha_star"]
W = np.array(sorted(pts))
al = np.array([pts[w] for w in W])
env = np.array([al[i:].min() for i in range(len(al))])  # feasible at W => feasible at every W' < W
ax.plot(W, al, "o", color=MUTED, ms=4, label="optimizer (best of restarts)")
ax.plot(W, env, "-", color=C[0], lw=2, label="monotone envelope")
ax.axhline(0, color=INK, lw=0.8)
ax.axhline(0.05, color=C[4], lw=1, ls="--", label="open loop, α = μ")
ax.set_xlabel("β-interval width W / π")
ax.set_ylabel("min over laws of max over β of α")
ax.set_title("(a) one fixed delayed law, unknown β", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=7, loc="lower right")

# (b) J_T vs beta
ax = fig.add_subplot(gs[0, 1:])
names = S["names"]
keys = sorted(S["eval"], key=float)  # beta / pi as strings
for i, (n, lab) in enumerate(names):
    ks = [k for k in keys if n in S["eval"][k]]
    ax.plot([float(k) for k in ks], [S["eval"][k][n]["J_T"] for k in ks], "o", ls=LS.get(n, "-"), color=C[i], lw=2,
            ms=5, label=lab)
ks = [k for k in keys if "trans" in S["eval"][k]]
if ks:
    ax.plot([float(k) for k in ks], [S["eval"][k]["trans"]["J_T"] for k in ks], "*", color=INK, ms=11,
            label="network trained at that β (knows β)")
ax.set_yscale("log")
ax.set_xlabel("β / π")
ax.set_ylabel("J_T = ⟨N R² + λ N u²⟩ over [0, 300]")
ax.set_title("(b) cost from synchrony, N = 2000 Kuramoto, β unknown to the controller", loc="left", fontsize=10)
ax.set_ylim(2, 2e5)
ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper right", handlelength=1.3, columnspacing=0.8, borderaxespad=0.2)

# (c) floor vs beta: same Kuramoto evaluation as (b)
ax = fig.add_subplot(gs[1, 0])
for i, (n, lab) in enumerate(S["names"]):
    if n in ("rob_lin", "rob_nd2", "adapt_gru_s2"):
        continue
    ks = [k for k in keys if n in S["eval"][k]]
    short = {"adapt_gru_s1": "GRU sync-trained", "adapt_gru_ft_s1": "GRU fine-tuned", "ce": "EKF bank + CE (β unknown)",
             "ce_oracle": "EKF + CE, β known"}
    ax.plot([float(k) for k in ks], [S["eval"][k][n]["floor_J"] for k in ks], "o", ls=LS.get(n, "-"), color=C[i],
            lw=1.8, ms=4, label=short.get(n, lab))
g = S["probe"][S["probe_names"][0][0]]["grid"]
ax.plot([x[0] for x in g], S["probe"][S["probe_names"][0][0]]["J_lqg"], "-", color=INK, lw=1.5,
        label="LQG bound (β known)")
ax.set_yscale("log")
ax.set_xlabel("β / π")
ax.set_ylabel("floor  N⟨R² + λ u²⟩, last 100 time units")
ax.set_title("(c) steady-state floor", loc="left", fontsize=10)
ax.set_ylim(0.1, 200)
ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=2, handlelength=1.2, columnspacing=0.6, borderaxespad=0.2)

# (d) phase of k_eff at the floor vs beta, over the first-order stability band
ax = fig.add_subplot(gs[1, 1])
bb, ph = np.meshgrid(np.linspace(0, 2, 241), np.linspace(-180, 180, 241))
ax.contourf(bb, ph, (np.cos(np.radians(ph) + np.pi * bb) < 0).astype(float), levels=[0.5, 1.5], colors=[GRID])
for i, (run, lab) in enumerate(S["probe_names"]):
    g = np.array(S["probe"][run]["grid"])
    k = g[:, 1] + 1j * g[:, 2]
    ax.scatter(g[:, 0], np.degrees(np.angle(k)), s=60 * np.abs(k) + 4, color=C[2 + i], edgecolor="white",
               linewidth=0.6, zorder=3, label=lab + " (size ∝ |k|)")
kl = np.array(S["probe"][S["probe_names"][0][0]]["k_lqg"])
ax.plot(g[:, 0], np.degrees(np.angle(kl[:, 0] + 1j * kl[:, 1])), "s", color=INK, ms=4, mfc="none", label="k_LQG(β)")
ax.set_xlim(-0.05, 1.95)
ax.set_ylim(-180, 180)
ax.set_yticks([-180, -90, 0, 90, 180])
ax.set_xlabel("β / π")
ax.set_ylabel("arg k(iω₀)  [deg]")
ax.set_title("(d) gain phase at the floor", loc="left", fontsize=10)
ax.text(1.93, 150, "gray: first-order stable,\n|k| cos(arg k + β) < 0", ha="right", fontsize=6.5, color=MUTED)
ax.legend(frameon=False, fontsize=6.5, loc="lower left")

# (e) jumps
ax = fig.add_subplot(gs[1, 2])
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
for i, J in enumerate(S["jumps"]):
    t = np.array(J["t"])
    ax.plot(t, J["NR2"], color=C[i], lw=1.6, label=f"β: {J['beta']}π → {J['beta'] + J['dbeta']}π")
    ax2.plot(t, np.degrees(np.angle(np.array(J["k_re"]) + 1j * np.array(J["k_im"]))), ":", color=C[i], lw=1.2)
ax.axvline(S["jump_at"], color=MUTED, lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("t")
ax.set_ylabel("N R²  (solid)")
ax2.set_ylabel("arg k_eff  [deg]  (dotted)")
ax2.set_ylim(-200, 200)
ax2.grid(False)
ax.set_title("(e) β jumps by π at t = 100 (no reset)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=7, loc="upper left")

out = ROOT / "figs/fig11_adapt.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
print("wrote", out)
