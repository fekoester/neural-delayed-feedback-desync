"""Train the neural delayed-feedback controller on the STATIONARY finite-N
objective J = N<R^2> + lam N<u^2>, with full BPTT, on the OA + finite-N-noise
surrogate (desync.systems.OANoise), whose stationary statistics equal those of
the N-oscillator network (docs/steady_state.md). The LQG bound
(scripts/lqg_bound.py) is the target.

Each iteration: B trajectories from incoherent z ~ CN(0, 1/N), zero history,
horizon T, loss averaged over [t_skip, T). The H2 cost of the controller's
linearization and the LQG bound are logged alongside.

    python scripts/train_stationary.py --beta 0.5 --lam 0.1 --out runs/stat_beta0.5
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from desync import controllers as C  # noqa: E402
from desync import simulate  # noqa: E402
from desync import stability as st  # noqa: E402
from desync.systems import OANoise  # noqa: E402
import h2_opt as H  # noqa: E402
import lqg_bound as LQ  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--beta", type=float, default=0.0, help="units of pi")
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--N", type=int, default=2000)
ap.add_argument("--B", type=int, default=64)
ap.add_argument("--T", type=float, default=200.0)
ap.add_argument("--t-skip", type=float, default=50.0)
ap.add_argument("--dt", type=float, default=0.02)
ap.add_argument("--iters", type=int, default=300)
ap.add_argument("--m", type=int, default=4)
ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64], help="0 = no MLP (u = u_max tanh(a.x / u_max))")
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--lr-tau", type=float, default=1e-2)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--log-every", type=int, default=5)
ap.add_argument("--init", choices=["incoherent", "sync", "alt"], default="incoherent",
                help="sync: start on the OA synchronized state (R* = 0.707, random phase, uncontrolled "
                     "history), so the loss includes the desynchronization transient")
ap.add_argument("--init-h2", default=None, help="h2_beta.json: start from the H2-optimal 4-delay linear controller at (beta, lam)")
ap.add_argument("--blend", default=None, metavar="BIG_JSON",
                help="train controllers.BlendedLinear instead: L_big from this linear-run summary (runs/linh2L_final.json "
                     "format, entry at --beta), L_small from the H2-optimal linear4 (--init-h2 file required)")
ap.add_argument("--blend-theta", type=float, default=0.1)
ap.add_argument("--blend-s", type=float, default=0.5)
ap.add_argument("--blend-d", type=float, default=0.4)
ap.add_argument("--beta-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                help="units of pi: draw beta per trajectory (stratified uniform) in [LO, HI); --beta is then ignored "
                     "except for logging the LQG reference")
ap.add_argument("--arch", choices=["delay", "gru"], default="delay", help="gru: controllers.AdaptiveGRU")
ap.add_argument("--gru-hidden", type=int, default=32)
ap.add_argument("--gru-every", type=int, default=5)
ap.add_argument("--alt-weight", type=float, default=10.0,
                help="--init alt (even iterations sync, odd incoherent): loss weight of the incoherent iterations")
ap.add_argument("--resume", default=None, help="ctrl.pt to start from (same architecture)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "args.json").write_text(json.dumps(vars(a), indent=1))
T0, beta = 2 * math.pi, a.beta * math.pi
DT = torch.float64
ctrl = C.NeuralDelay(m=a.m, hidden=tuple(h for h in a.hidden if h > 0),  # --hidden 0: saturated linear tau_init=np.linspace(0.25, 1.0, a.m) * T0,
                     tau_min=2 * a.dt, tau_max=2 * T0, u_max=2.0, dtype=DT)
with torch.no_grad():
    ctrl.lin.normal_(0, 0.05)
    if not any(h > 0 for h in a.hidden):  # linear-only: same N(0, 0.05) start as the skip connection
        ctrl.mlp[-1].weight.zero_()
if a.arch == "gru":
    ctrl = C.AdaptiveGRU(m=a.m, hidden=a.gru_hidden, tau_init=np.linspace(0.05, 0.5, a.m) * T0, tau_min=2 * a.dt,
                         tau_max=2 * T0, every=a.gru_every, dtype=DT)
if a.blend:
    if not a.init_h2:
        raise SystemExit("--blend needs --init-h2 for the small-amplitude law")
    Bg = json.loads(Path(a.blend).read_text())["runs"]
    Bg = [v for v in Bg.values() if abs(v["beta"] - a.beta) < 1e-9][0]
    Ls = [r for r in json.loads(Path(a.init_h2).read_text()) if r["kind"] == "linear4"
          and abs(r["beta"] - a.beta * math.pi) < 1e-6 and abs(r["lam"] - a.lam) < 1e-9][0]
    ctrl = C.BlendedLinear((Bg["a0"], Bg["a"], Bg["taus"]), (Ls["a0"], Ls["a"], Ls["taus"]),
                           theta=a.blend_theta, s=a.blend_s, d=a.blend_d, tau_min=2 * a.dt, tau_max=2 * T0, dtype=DT)
    print("init blend:", json.dumps(ctrl.describe()), flush=True)
elif a.init_h2:
    L = [r for r in json.loads(Path(a.init_h2).read_text()) if r["kind"] == "linear4"
         and abs(r["beta"] - a.beta * math.pi) < 1e-6 and abs(r["lam"] - a.lam) < 1e-9][0]
    ctrl.init_linear(L["a0"], L["a"], L["taus"], mlp_scale=0.0 if not any(h > 0 for h in a.hidden) else 1e-2)
    print(f"init from H2-optimal linear4: a0 {L['a0']:.3f} a {L['a']} taus {L['taus']}", flush=True)
if a.resume:
    ctrl.load_state_dict(torch.load(a.resume, map_location="cpu", weights_only=False))
    print(f"resumed from {a.resume}", flush=True)
dly = ctrl.delay_parameters() if hasattr(ctrl, "delay_parameters") else [ctrl.theta]
opt = torch.optim.Adam([
    {"params": [p for p in ctrl.parameters() if all(p is not q for q in dly)], "lr": a.lr},
    {"params": dly, "lr": a.lr_tau},
])
gen = torch.Generator().manual_seed(a.seed + 1)
lqg = LQ.lqg(a.lam, beta)
print(f"LQG bound J = {lqg['J_lqg']:.4f}  (full state {lqg['J_full']:.4f})", flush=True)
log, t0 = [], time.time()
for it in range(a.iters + 1):
    if a.beta_range:
        lo, hi = a.beta_range
        bb = math.pi * (lo + (hi - lo) * (torch.arange(a.B, dtype=DT) + torch.rand(a.B, generator=gen, dtype=DT)) / a.B)
    else:
        bb = beta
    sysm = OANoise(a.B, H.W0, H.DELTA, 0.2, a.N, beta=bb, dtype=DT)
    z0 = torch.complex(torch.randn(a.B, generator=gen, dtype=DT), torch.randn(a.B, generator=gen, dtype=DT))
    z0 = z0 * math.sqrt(0.5 / a.N)
    sim = simulate.Simulator(sysm, ctrl, dt=a.dt, differentiable=True, generator=gen,
                             max_delay=2 * T0 + 5 * a.dt)
    mode = a.init if a.init != "alt" else ("sync" if it % 2 == 0 else "incoherent")
    if mode == "sync":
        with torch.no_grad():
            z0 = sysm.init_state(generator=gen)
            z0 = sim.warmup(z0, 2 * T0 + 10 * a.dt)
            z0 = z0[0] if isinstance(z0, tuple) else z0
    else:
        sim.load_history(torch.zeros(a.B, sim.hist.L, dtype=DT),
                         torch.zeros(a.B, sim.hist_c.L, dtype=torch.complex128) if sim.hist_c is not None else None)
    opt.zero_grad(set_to_none=True)
    _, ro = sim.run(z0, a.T, t_skip=a.t_skip, record=False)
    Li = a.N * (ro.terms["R2"] + a.lam * ro.terms["u2"])  # per trajectory
    NR2, Nu2 = a.N * ro.terms["R2"].mean(), a.N * ro.terms["u2"].mean()
    L = NR2 + a.lam * Nu2
    (L * (a.alt_weight if a.init == "alt" and mode == "incoherent" else 1.0)).backward()
    gn = torch.nn.utils.clip_grad_norm_(ctrl.parameters(), a.clip)
    opt.step()
    if (it % a.log_every == 0 or it == a.iters) and (a.beta_range or a.arch == "gru"):
        nbin = 8
        lo, hi = a.beta_range if a.beta_range else (a.beta, a.beta + 1e-9)
        bins = [float(Li[i * a.B // nbin:(i + 1) * a.B // nbin].mean()) for i in range(nbin)]
        rec = dict(it=it, L=L.item(), NR2=NR2.item(), Nu2=Nu2.item(), grad_norm=float(gn), L_bins=bins,
                   bin_beta=[lo + (hi - lo) * (i + 0.5) / nbin for i in range(nbin)], t=time.time() - t0,
                   taus=ctrl.delays().detach().tolist(), mode=mode)
        log.append(rec)
        print(f"it {it:4d} [{mode[:4]}] batch J {L.item():.4f} (NR2 {NR2.item():.3f} Nu2 {Nu2.item():.3f}) | per beta-bin "
              + " ".join(f"{v:.2f}" for v in bins) + f" | |g| {float(gn):.1e} [{rec['t']:.0f}s]", flush=True)
        (out / "log.json").write_text(json.dumps(log))
        torch.save(ctrl.state_dict(), out / "ctrl.pt")
    elif it % a.log_every == 0 or it == a.iters:
        a0, av, tv = st.linearize_controller(ctrl)
        a0, av, tv = float(a0), np.asarray(av, float).tolist(), np.asarray(tv, float).tolist()
        hr, hu = H.h2_cost(a0, av, tv, beta)
        ab = H.abscissa(a0, av, tv, beta)
        rec = dict(it=it, L=L.item(), NR2=NR2.item(), Nu2=Nu2.item(), grad_norm=float(gn), a0=a0, a=av, taus=tv,
                   h2_NR2=hr, h2_Nu2=hu, h2_J=hr + a.lam * hu, oa_abscissa=ab, J_lqg=lqg["J_lqg"],
                   t=time.time() - t0)
        if hasattr(ctrl, "describe"):
            rec["blend"] = ctrl.describe()
        log.append(rec)
        print(f"it {it:4d} [{mode[:4]}] batch J {L.item():.4f} | H2 J {rec['h2_J']:.4f} (LQG {lqg['J_lqg']:.4f}, "
              f"gap {100 * (rec['h2_J'] / lqg['J_lqg'] - 1):+.1f}%) abscissa {ab:+.3f} "
              f"a0 {a0:+.2f} a {np.round(av, 2).tolist()} tau/T0 {np.round(np.array(tv) / T0, 3).tolist()} "
              f"|g| {float(gn):.1e} [{rec['t']:.0f}s]"
              + (f" | theta {rec['blend']['theta']:.3g} s {rec['blend']['s']:.3g} d {rec['blend']['d']:.3g}" if "blend" in rec else ""),
              flush=True)
        (out / "log.json").write_text(json.dumps(log))
        torch.save(ctrl.state_dict(), out / "ctrl.pt")
print("done", flush=True)
