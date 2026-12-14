"""Overview figures for the generated data and training runs.

    python scripts/plot_overview.py --data data/small --runs runs/oa_main --out figs

Produces (whatever inputs exist):
  fig1_oa_charts.png     OA spectral abscissa of R=0 under Pyragas / RP feedback,
                         with the finite-N Kuramoto sweep outcomes overlaid
  fig2_baselines.png     R(t) under Pyragas vs PHT, and PHT R_final vs gain
                         against the exact OA rotating solution
  fig3_populations.png   free-running mean fields and spectra of the populations
  fig4_training.png      neural controller: loss, learned delays, linearization,
                         OA abscissa, eval traces
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desync.stability import oa_pht_rotating  # noqa: E402

# reference categorical palette (fixed order), diverging pair, text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "legend.frameon": False, "axes.titlesize": 10,
    "axes.titleweight": "bold",
})


def load(p):
    return torch.load(p, weights_only=False, map_location="cpu")


def meta(p):
    return json.loads(Path(p).with_suffix(".json").read_text())


def np_(x):
    return x.numpy() if torch.is_tensor(x) else np.asarray(x)


# ----------------------------------------------------------------------------- fig 1
def fig_oa_charts(data, out):
    fp, fr = data / "oa_chart_pyragas.pt", data / "oa_chart_rp.pt"
    if not fp.exists():
        return
    charts = [(fp, "Pyragas  u = k[X(t-τ) - X(t)]")]
    if fr.exists():
        charts.append((fr, "Rosenblum-Pikovsky  u = k X(t-τ)"))
    sweeps = {"oa_chart_pyragas.pt": [data / "sweep_kuramoto_pyragas.pt", data / "sweep_oa_pyragas.pt"]}
    fig, axs = plt.subplots(1, len(charts), figsize=(5.6 * len(charts), 4.6), squeeze=False)
    for ax, (f, title) in zip(axs[0], charts):
        d, m = load(f), meta(f)
        g, t, A = np_(d["gains"]), np_(d["taus"]), np_(d["abscissa"])
        T = 2 * np.pi / m["w0"]
        lim = float(np.nanpercentile(np.abs(A), 97))  # tau->0 corner has huge outliers
        im = ax.pcolormesh(t / T, g, np.clip(A, -lim, lim), cmap="RdBu_r", shading="auto",
                           norm=TwoSlopeNorm(0, -lim, lim), rasterized=True)
        ax.contour(t / T, g, A, levels=[0], colors=INK, linewidths=1.2)
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label("max Re λ of R = 0  (OA, Chebyshev)")
        ax.set_xlabel("delay τ / T₀")
        ax.set_ylabel("gain k")
        ax.set_title(title, loc="left")
        ax.grid(False)
        for sp in sweeps.get(f.name, []):
            if not sp.exists():
                continue
            s, sm = load(sp), meta(sp)
            if sm["name"] != "kuramoto":
                continue
            G, Tt = np.meshgrid(np_(s["gains"]), np_(s["taus"]), indexing="ij")
            Rf = np_(s["R_final"])
            thr = 3 / np.sqrt(sm["N"])
            ok = Rf < thr
            ax.scatter(Tt[ok] / T, G[ok], s=14, marker="o", facecolor="white",
                       edgecolor=INK, lw=0.8, label=f"Kuramoto N={sm['N']}: R_final < 3/√N")
            ax.scatter(Tt[~ok] / T, G[~ok], s=14, marker="x", color=INK, lw=0.8,
                       label="Kuramoto: stays synchronized")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.5)
    fig.suptitle(f"Linear stability of incoherence under delayed mean-field feedback   "
                 f"(K={m['K']}, Δ={m['Delta']}, ω₀={m['w0']};  blue = R=0 stable)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig1_oa_charts.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- fig 2
def fig_baselines(data, out):
    fp, fh = data / "sweep_kuramoto_pyragas.pt", data / "sweep_kuramoto_pht.pt"
    if not (fp.exists() and fh.exists()):
        return
    P, H = load(fp), load(fh)
    mP = meta(fp)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))

    # (a) R(t) at the best (lowest <R^2>) point of each controller
    ax = axs[0]
    for d, name, col in [(P, "Pyragas", C[0]), (H, "PHT (nonlinear)", C[1])]:
        R2 = np_(d["R2"])
        i, j = np.unravel_index(np.nanargmin(R2), R2.shape)
        tt, Rt = np_(d["t"]), np_(d["R_trace"])[i, j]
        ax.plot(tt, Rt, color=col,
                label=f"{name}: k={float(d['gains'][i]):.2f}, τ={float(d['taus'][j]):.2f}")
    ax.axhline(1 / np.sqrt(mP["N"]), color=INK2, ls="--", lw=1)
    ax.text(np_(P["t"])[-1], 1 / np.sqrt(mP["N"]) * 1.15,
            "1/√N", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("t  (control on at t = 0)")
    ax.set_ylabel("order parameter R(t)")
    ax.set_title("(a) best point of each sweep, Kuramoto N=%d" % mP["N"], loc="left")
    ax.legend(fontsize=7.5, loc="lower left")

    # (b) PHT: R_final vs gain at best tau, against exact OA rotating states
    ax = axs[1]
    g, t = np_(H["gains"]), np_(H["taus"])
    R2 = np_(H["R2"])
    j = np.unravel_index(np.nanargmin(R2), R2.shape)[1]
    Rf = np_(H["R_final"])[:, j]
    pos = g > 0
    ax.plot(g[pos], Rf[pos], "o", color=C[1], ms=6, label="Kuramoto simulation")
    kk = np.geomspace(max(g[pos].min(), 1e-2), g.max(), 60)
    Rth = []
    for k in kk:
        s = oa_pht_rotating(0.2, 0.05, 1.0, k, float(t[j]))
        Rth.append(min(s)[0] if s else np.nan)
    ax.plot(kk, Rth, color=INK, lw=1.4, label="exact OA rotating state")
    ax.plot(kk, np.sqrt((0.2 - 0.1) / kk), color=INK2, ls=":", lw=1.2, label="√((K-2Δ)/k)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("PHT gain k"); ax.set_ylabel("R_final")
    ax.set_title(f"(b) PHT never reaches R=0: R ~ k^(-1/2)  (τ={t[j]:.2f})", loc="left")
    ax.legend(fontsize=7.5)

    # (c) the two costs: <R^2> vs <u^2> cloud for both sweeps
    ax = axs[2]
    for d, name, col in [(P, "Pyragas", C[0]), (H, "PHT", C[1])]:
        x, y = np_(d["u2"]).ravel(), np_(d["R2"]).ravel()
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
        ax.scatter(x[ok], y[ok], s=12, color=col, alpha=0.75, edgecolor="white", lw=0.4, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("control power ⟨u²⟩"); ax.set_ylabel("residual synchrony ⟨R²⟩")
    ax.set_title("(c) cost plane: every (k, τ) of both sweeps", loc="left")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "fig2_baselines.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- fig 3
def fig_populations(data, out):
    names = [("kuramoto", "Kuramoto (Lorentzian ω)"), ("bvdp", "Bonhoeffer-van der Pol"),
             ("hindmarsh_rose", "Hindmarsh-Rose (bursting)")]
    names = [(n, l) for n, l in names if (data / f"free_{n}.pt").exists()]
    if not names:
        return
    fig, axs = plt.subplots(len(names), 3, figsize=(14, 2.5 * len(names)), squeeze=False,
                            gridspec_kw=dict(width_ratios=[2.2, 1.2, 1.2]))
    for r, (n, lab) in enumerate(names):
        d = load(data / f"free_{n}.pt")
        X, R, dt = np_(d["X"])[0], np_(d["R"])[0], d["dt_rec"]
        tt = np.arange(len(X)) * dt
        w = int(min(len(X), 400 / dt)) if n == "kuramoto" else int(min(len(X), 1000 / dt))
        ax = axs[r, 0]
        ax.plot(tt[:w], X[:w], color=C[0], lw=0.9)
        ax.set_ylabel("mean field X(t)")
        ax.set_title(f"{lab}", loc="left")
        ax = axs[r, 1]
        Rall = np_(d["R"])
        for b in range(Rall.shape[0]):
            ax.plot(tt[:w], Rall[b, :w], color=C[b % 8], lw=0.8, alpha=0.9)
        ax.set_ylim(0, 1.02); ax.set_ylabel("R(t)  (4 realizations)")
        ax = axs[r, 2]
        f, p = np_(d["freq"]), np_(d["psd"])
        ax.semilogy(2 * np.pi * f[1:], p[1:], color=C[0], lw=0.9)
        k = np.argmax(p[1:]) + 1
        ax.axvline(2 * np.pi * f[k], color=INK2, ls="--", lw=0.8)
        ax.text(2 * np.pi * f[k], p[k], f"  Ω={2*np.pi*f[k]:.3f}\n  T={1/f[k]:.1f}",
                va="top", fontsize=8, color=INK)
        ax.set_xlim(0, 4 * 2 * np.pi * f[k]); ax.set_ylabel("PSD of X")
        if r == len(names) - 1:
            axs[r, 0].set_xlabel("t"); axs[r, 1].set_xlabel("t"); ax.set_xlabel("angular frequency")
    fig.suptitle("Uncontrolled populations: the targets the controller must desynchronize",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig3_populations.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- fig 4
def fig_training(run, out, tag):
    lp = run / "log.json"
    if not lp.exists():
        return
    log = json.loads(lp.read_text())
    it = np.array([r["it"] for r in log])
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.6))
    ax = axs[0, 0]
    ax.semilogy(it, [r["L"] / max(1, 1) for r in log], color=INK, label="loss (sum over TBPTT segs)")
    ax.semilogy(it, [r["R2"] for r in log], color=C[0], label="⟨R²⟩")
    ax.semilogy(it, [r["u2"] for r in log], color=C[1], label="⟨u²⟩")
    ax.set_xlabel("iteration"); ax.set_title("(a) objective ⟨R²⟩ + λ⟨u²⟩", loc="left")
    ax.legend(fontsize=7.5)

    ax = axs[0, 1]
    taus = np.array([r["taus"] for r in log])
    for i in range(taus.shape[1]):
        ax.plot(it, taus[:, i], color=C[i % 8], label=f"τ{i+1}")
    T0 = 2 * np.pi
    for f, s in [(0.25, "T/4"), (0.5, "T/2"), (1.0, "T")]:
        ax.axhline(f * T0, color=INK2, ls=":", lw=0.8)
        ax.text(it[-1], f * T0, s, ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlabel("iteration"); ax.set_ylabel("delay")
    ax.set_title("(b) learned delays (T₀ = 2π/ω₀)", loc="left")
    ax.legend(fontsize=7.5, ncol=2)

    ax = axs[0, 2]
    a = np.array([r["a"] for r in log])
    ax.plot(it, [r["a0"] for r in log], color=INK, label="a₀ (instantaneous)")
    for i in range(a.shape[1]):
        ax.plot(it, a[:, i], color=C[i % 8], label=f"a{i+1} on X(t-τ{i+1})")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("iteration"); ax.set_title("(c) Jacobian at origin: u ≈ a₀X + Σ aᵢ X(t-τᵢ)", loc="left")
    ax.legend(fontsize=7)

    ax = axs[1, 0]
    if "oa_abscissa" in log[0]:
        ab = np.array([r["oa_abscissa"] for r in log])
        ax.plot(it, ab, color=C[6])
        ax.axhline(0, color=INK, lw=1)
        ax.fill_between(it, ab, 0, where=ab < 0, color=C[0], alpha=0.12, lw=0)
        ax.text(it[0], 0, "  R=0 unstable ↑ / stable ↓", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlabel("iteration"); ax.set_ylabel("max Re λ")
    ax.set_title("(d) OA spectral abscissa of the linearized controller", loc="left")

    tp, tj = run / "eval_traces.pt", run / "eval_traces.json"
    if tp.exists() or tj.exists():
        e = load(tp) if tp.exists() else {k: np.asarray(v) for k, v in json.loads(tj.read_text()).items()}
        tt, R, u = np_(e["t"]), np_(e["R"]), np_(e["u"])
        tu = np_(e["t_u"]) if "t_u" in e else tt
        ax = axs[1, 1]
        for b in range(min(8, R.shape[0])):
            ax.semilogy(tt, np.maximum(R[b], 1e-18), color=C[b % 8], lw=0.9, alpha=0.9)
        ax.set_xlabel("t (control on at t = 0)"); ax.set_ylabel("R(t)")
        lam = -float(log[-1].get("oa_abscissa", np.nan))
        t0 = 60.0
        if np.isfinite(lam):
            i0 = np.searchsorted(tt, t0)
            ax.plot(tt, R[0, i0] * np.exp(-lam * (tt - tt[i0])), color=INK, ls="--", lw=1,
                    label=f"OA linear rate e^(-{lam:.3f} t)")
            ax.legend(fontsize=7.5, loc="upper right")
        ax.set_ylim(1e-18, 1.5)
        ax.set_title("(e) evaluation from synchronized states (R₀ = 0.707)", loc="left")
        ax = axs[1, 2]
        for b in range(min(4, u.shape[0])):
            ax.plot(tu, u[b], color=C[b % 8], lw=1.0, marker="o", ms=2)
        ax.set_xlim(tu[0], tu[0] + min(60, tu[-1] - tu[0]))
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("t"); ax.set_ylabel("u(t)")
        ax.set_title("(f) control signal: a decaying kick, then u → 0", loc="left")
    else:
        axs[1, 1].axis("off"); axs[1, 2].axis("off")
        axs[1, 1].text(0.5, 0.5, "evaluation pending", ha="center", color=INK2)
    fig.suptitle(f"Neural delayed-feedback controller, training run '{tag}'",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"fig4_training_{tag}.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/small")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_oa_charts(data, out)
    fig_baselines(data, out)
    fig_populations(data, out)
    for r in a.runs:
        fig_training(Path(r), out, Path(r).name)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
