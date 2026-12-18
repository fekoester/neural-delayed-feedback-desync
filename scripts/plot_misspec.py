"""Figure 13: model uncertainty. Reads runs/misspec_summary.json (scripts/summarize_misspec.py).

(a) beta = 0 (on the beta grid of every bank): transient cost relative to the beta bank with the TRUE model,
    for each mis-specified plant;
(b) beta = 0.1 pi (between grid points): the designed adaptive controllers only;
(c) the joint bank's frequency estimate against the true w0.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "runs/misspec_summary.json").read_text())
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
XL = {"nominal": "nominal", "w0_0.8": "ω₀ 0.8", "w0_0.9": "ω₀ 0.9", "w0_1.1": "ω₀ 1.1", "w0_1.25": "ω₀ 1.25",
      "Delta_0.035": "Δ 0.035", "Delta_0.065": "Δ 0.065", "K_0.16": "K 0.16", "K_0.25": "K 0.25",
      "gauss": "Gaussian g(ω)"}
SER = [("h2_linear4", "linear 4-delay, nominal (β known)", "#9ca3af", "s"),
       ("neural", "neural, trained at nominal (β known)", "#19a979", "*"),
       ("ce_oracle", "CE, nominal model, β known", "#6b7280", "D"),
       ("ce", "CE, nominal model, β bank (M = 64)", "#e8743b", "o"),
       ("ce_joint", "CE, joint (β, ω₀) bank (64 × 13)", "#525df4", "o")]

fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1.0], wspace=0.3))
for ax, b, title in [(axs[0], "0", "(a) β = 0 (on the grid of every bank)"),
                     (axs[1], "0.1", "(b) β = 0.1π (between grid points)")]:
    tags = [t for t in S["order"] if f"{t}|{b}" in S["rows"]]
    x = np.arange(len(tags))
    n = len(SER)
    for j, (k, lab, col, mk) in enumerate(SER):
        xs, ys, es = [], [], []
        for i, t in enumerate(tags):
            e = S["rows"][f"{t}|{b}"]["ctrl"].get(k)
            if e:
                xs.append(i + (j - (n - 1) / 2) * 0.13)
                ys.append(e["A_rel_pct"][0])
                es.append(2 * e["A_rel_pct"][1])
        if xs:
            ax.errorbar(xs, ys, yerr=es, fmt=mk, color=col, ms=8 if mk == "*" else 5, lw=1, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([XL[t] for t in tags], rotation=35, ha="right")
    for i, t in enumerate(tags):
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, color=GRID, alpha=0.35, lw=0)
    ax.set_xlim(-0.5, len(tags) - 0.5)
    ax.set_ylabel("transient cost A vs. β bank with the true model  [%]")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=5, bbox_to_anchor=(0.42, -0.1))
lo = min(axs[0].get_ylim()[0], axs[1].get_ylim()[0])
hi = max(axs[0].get_ylim()[1], axs[1].get_ylim()[1])
for ax in axs[:2]:
    ax.set_ylim(lo, hi)

ax = axs[2]
tags = S["order"]
for b, mk, col, dx in [("0", "o", "#525df4", -0.12), ("0.1", "^", "#945ecf", 0.12)]:
    xs, ys = [], []
    for i, t in enumerate(tags):
        r = S["rows"].get(f"{t}|{b}")
        if r and "ce_joint" in r["ctrl"]:
            xs.append(i + dx)
            ys.append(r["ctrl"]["ce_joint"]["w0_hat_med"])
    ax.plot(xs, ys, mk, color=col, ms=6, lw=0, label=f"ω̂₀, β = {b}π" if b != "0" else "ω̂₀, β = 0")
tw = [((S["rows"].get(f"{t}|0") or {}).get("plant") or {}).get("w0", 1.0) for t in tags]
ax.plot(range(len(tags)), tw, "_", color=INK, ms=16, mew=2, label="true ω₀")
ax.axhspan(0.7, 1.3, color=GRID, alpha=0.3, lw=0)
ax.set_ylim(0.65, 1.35)
ax.set_xticks(range(len(tags)))
ax.set_xticklabels([XL[t] for t in tags], rotation=35, ha="right")
ax.set_ylabel("joint bank's ω̂₀ at t = 300 (median of 32)")
ax.set_title("(c) frequency estimate (grid 0.7–1.3)", loc="left", fontsize=10, color=INK)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.grid(True, axis="y", color=GRID, lw=0.6)
out = ROOT / "figs/fig13_misspec.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("wrote", out)
