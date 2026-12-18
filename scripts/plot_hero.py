"""Overview figure for the README (figs/fig0_hero.png).

One synchronized N = 2000 Kuramoto population (R ~ 0.7), observed only through the
mean field X = R cos(Psi). At t = 0 the transient-trained neural delayed-feedback
controller (runs/trans_s1_beta0) is switched on; the same start without control is
shown for comparison.

(a) phase snapshots on the unit circle (200 of the 2000 oscillators drawn) with the
    order-parameter arrow R e^{i Psi};
(b) R(t), controlled vs uncontrolled;
(c) the stimulation u(t) the controller applies.

    python scripts/plot_hero.py
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from desync import controllers as C  # noqa: E402
from desync import datasets as ds  # noqa: E402
from desync import simulate  # noqa: E402

torch.manual_seed(0)
T0 = 2 * math.pi
N = 2000
SNAP = [0.0, 1.5, 3.0, 30.0]
T_END = 40.0
T_PRE = 10.0

bank, meta = ds.sync_bank("kuramoto", 1, N, T_trans=600.0, max_delay=2 * T0 + 0.1, seed=7)
bank["over"] = dict(bank["over"], beta=0.0)

run_dir = ROOT / "runs/trans_s1_beta0"
ra = json.loads((run_dir / "args.json").read_text())
net = C.NeuralDelay(m=ra["m"], hidden=tuple(h for h in ra["hidden"] if h > 0),
                    tau_init=np.linspace(0.25, 1, ra["m"]) * T0, tau_min=2 * ra["dt"], tau_max=2 * T0,
                    u_max=2.0, dtype=torch.float64)
net.load_state_dict(torch.load(run_dir / "ctrl.pt", map_location="cpu", weights_only=False))


def simulate_from_sync(ctrl):
    sysm, info, x, Xh, Zh = ds.load_bank(bank, device="cpu", dtype=torch.float64)
    sim = simulate.Simulator(sysm, ctrl, dt=info["dt"], max_delay=(Xh.shape[1] - 5) * info["dt"])
    sim.load_history(Xh, Zh)
    ts, Rs, us, snaps = [], [], [], {}
    t_now = 0.0
    edges = sorted(set(SNAP + [T_END]))
    with torch.no_grad():
        for t_next in edges:
            if t_now in SNAP:
                snaps[t_now] = x[0].numpy().copy()
            if t_next > t_now:
                x, ro = sim.run(x, t_next - t_now, record_every=2)
                ts.append(ro.t.numpy() - ro.t.numpy()[0] + t_now)
                Rs.append(ro.R[0].numpy())
                us.append(ro.u[0].numpy())
                t_now = t_next
    if T_END in SNAP:
        snaps[T_END] = x[0].numpy().copy()
    return np.concatenate(ts), np.concatenate(Rs), np.concatenate(us), snaps


t_c, R_c, u_c, snaps = simulate_from_sync(net)
t_0, R_0, _, _ = simulate_from_sync(C.Zero())
Rtr = bank["R_trace"][0].numpy()  # warm-up R, sampled once per time unit
pre_R = Rtr[-int(T_PRE) - 1:]
pre_t = np.linspace(-T_PRE, 0, len(pre_R))

# ---------------------------------------------------------------- figure
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
CTRL, FREE = "#2a6fdb", "#9ca3af"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

fig = plt.figure(figsize=(12, 6.4))
outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.38)
top = outer[0].subgridspec(1, len(SNAP), wspace=0.12)
bot = outer[1].subgridspec(1, 2, wspace=0.22)
rng = np.random.default_rng(1)
show = rng.choice(N, 200, replace=False)
for j, ts_ in enumerate(SNAP):
    ax = fig.add_subplot(top[0, j])
    ph = snaps[ts_]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=GRID, lw=1.2, zorder=0)
    ax.scatter(np.cos(ph[show]), np.sin(ph[show]), s=9, color=CTRL, alpha=0.55, lw=0)
    z = np.exp(1j * ph).mean()
    ax.annotate("", xy=(z.real, z.imag), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.0, mutation_scale=12))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    lab = "t = 0: control on" if ts_ == 0 else f"t = {ts_:g}"
    ax.set_title(f"{lab}\nR = {abs(z):.2f}", fontsize=10, color=INK)
fig.text(0.125, 0.985, r"(a) phases of the oscillators (200 of 2000 drawn); arrow = order parameter $R\,e^{i\Psi}$",
         fontsize=10.5, color=INK)

ax = fig.add_subplot(bot[0, 0])
ax.plot(np.r_[pre_t, t_0], np.r_[pre_R, R_0], color=FREE, lw=1.6, label="no control")
ax.plot(t_c, R_c, color=CTRL, lw=1.8, label="learned delayed feedback")
ax.axvline(0, color=MUTED, lw=0.8, ls=":")
ax.plot(pre_t, pre_R, color=FREE, lw=1.6)
ax.set_xlim(-T_PRE, T_END)
ax.set_ylim(0, 0.85)
ax.set_xlabel("time  (one oscillation period = 2π ≈ 6.3)")
ax.set_ylabel("synchrony R")
ax.set_title("(b) synchrony R(t): only X = R cos Ψ is measured", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, loc="center right")
ax.grid(True, color=GRID, lw=0.6)

ax = fig.add_subplot(bot[0, 1])
ax.plot(np.r_[pre_t, t_c], np.r_[0 * pre_t, u_c], color=CTRL, lw=1.2)
ax.axvline(0, color=MUTED, lw=0.8, ls=":")
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xlim(-T_PRE, T_END)
ax.set_ylim(-2.2, 2.2)
ax.set_xlabel("time")
ax.set_ylabel("stimulation u(t)   (|u| ≤ 2)")
ax.set_title("(c) the controller's output: a strong kick, then almost nothing", loc="left", fontsize=10.5, color=INK)
ax.grid(True, color=GRID, lw=0.6)

out = ROOT / "figs/fig0_hero.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("wrote", out, " R(30) =", R_c[np.searchsorted(t_c, 30.0)], " R_free(30) =", R_0[np.searchsorted(t_0, 30.0)])
