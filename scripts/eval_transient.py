"""Transient + floor benchmark from synchrony, N-oscillator Kuramoto with i.i.d.
Lorentzian frequencies (or the OA-noise surrogate).

All controllers start from the same synchronized states (R ~ 0.7) and run for T.
Reported per controller: mean N R^2(t) curve, J_T = <N R^2 + lam N u^2> over
[0, T), time until N<R^2> first drops below `--hit` (default 10, i.e. R ~ 0.07
at N = 2000), and the floor <N R^2> over [T - 100, T).

    python scripts/eval_transient.py --beta 0.5 --stat runs/stat_beta0.5 runs/trans_beta0.5 \
        --h2-json runs/h2_beta.json --out runs/transient_beta0.5.json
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
from desync import controllers as C  # noqa: E402
from desync import datasets as ds  # noqa: E402
from desync import simulate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--beta", type=float, default=0.0, help="units of pi")
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--N", type=int, default=2000)
ap.add_argument("--n-states", type=int, default=32)
ap.add_argument("--T", type=float, default=300.0)
ap.add_argument("--hit", type=float, default=10.0)
ap.add_argument("--record-every", type=int, default=5, help="steps between samples (dt = 0.02)")
ap.add_argument("--stat", nargs="*", default=[], help="train_stationary.py run dirs")
ap.add_argument("--kur", nargs="*", default=[], help="train.py run dirs (NeuralDelay)")
ap.add_argument("--h2-json", default=None)
ap.add_argument("--h2-kinds", nargs="*", default=["proportional", "rp", "pyragas", "linear4"])
ap.add_argument("--switched", nargs="+", action="append", default=[], metavar="ARG",
                help="BIG SMALL THETA [WIDTH]: amplitude gain schedule (controllers.AmplitudeSwitched). "
                     "BIG/SMALL: a train_stationary run dir or 'h2' (H2-optimal linear4 at this beta, needs --h2-json)")
ap.add_argument("--dfsched", nargs=2, action="append", default=[], metavar=("JSON", "NAME"),
                help="DFScheduled from controller NAME's describing function in JSON (scripts/describing_function.py)")
ap.add_argument("--dfsched-theory", nargs=2, type=float, action="append", default=[], metavar=("THETA", "WIDTH"),
                help="DFScheduled, theory schedule: N = k_LQG(i w0) -> full-state transient-optimal gain "
                     "(runs/oa_transient_bound.json), polar interpolation with sigmoid(ln(a/THETA)/WIDTH)")
ap.add_argument("--q-delay", type=float, default=math.pi / 2, help="quadrature tap of DFScheduled")
ap.add_argument("--t-split", type=float, default=5.0, help="A is also split into [0, t_split) and [t_split, T)")
ap.add_argument("--quantiles", action="store_true", help="quantile frequency grid instead of i.i.d.")
ap.add_argument("--ce", action="store_true",
                help="add the designed adaptive baseline controllers.CertaintyEquivalence (EKF bank over beta + "
                     "certainty-equivalence control) and its oracle (true beta)")
ap.add_argument("--ce-M", type=int, default=32)
ap.add_argument("--ce-q", type=float, nargs="*", default=[10.0], help="process-noise multipliers")
ap.add_argument("--ce-rsw", type=float, default=0.1)
ap.add_argument("--ce-hazard", type=float, nargs="*", default=[1e-3], help="per-step model-switch probability")
ap.add_argument("--ce-matched", action="store_true",
                help="also run the CE controller with the TRUE plant parameters (w0, Delta, K) in its filters and "
                     "the LQR gain recomputed for them (default CE assumes the nominal w0 = 1, Delta = 0.05, K = 0.2)")
ap.add_argument("--ce-joint", type=float, nargs=3, default=None, metavar=("LO", "HI", "N"),
                help="also run the joint (beta, w0) bank: --ce-M beta hypotheses x N w0 hypotheses in [LO, HI]")
ap.add_argument("--w0", type=float, default=1.0, help="true plant: centre frequency")
ap.add_argument("--Delta", type=float, default=0.05, help="true plant: Lorentzian half-width")
ap.add_argument("--K", type=float, default=0.2, help="true plant: coupling")
ap.add_argument("--freq", choices=["lorentzian", "gaussian"], default="lorentzian")
ap.add_argument("--sigma", type=float, default=None,
                help="Gaussian sd (default: same K_c = 2/(pi g(w0)) as the Lorentzian, sigma = Delta sqrt(pi/2))")
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device(a.device)
DT = torch.float64 if a.device == "cpu" else torch.float32
T0, beta = 2 * math.pi, a.beta * math.pi
t0 = time.time()
plant = dict(w0=a.w0, Delta=a.Delta, K=a.K)
if a.freq == "gaussian":
    plant.update(freq="gaussian", sigma=a.sigma if a.sigma is not None else a.Delta * math.sqrt(math.pi / 2))
bank, meta = ds.sync_bank("kuramoto", a.n_states, a.N, T_trans=600.0, max_delay=2 * T0 + 5 * 0.02,
                          quantiles=a.quantiles, device=dev, dtype=DT, seed=7, **plant)
bank["over"] = dict(bank["over"], beta=beta)
print(f"bank ready: R = {meta['R_final_mean']:.3f} [{time.time() - t0:.0f}s]", file=sys.stderr, flush=True)
hl = bank["X_hist"].shape[1]
idx = torch.arange(a.n_states)


def run(ctrl, repeat=None):
    sysm, info, x, Xh, Zh = ds.load_bank(bank, idx=idx, repeat=repeat, device=dev, dtype=DT)
    sim = simulate.Simulator(sysm, ctrl.to(dev), dt=info["dt"], max_delay=(Xh.shape[1] - 5) * info["dt"])
    sim.load_history(Xh, Zh)
    with torch.no_grad():
        _, ro = sim.run(x, a.T, t_skip=0.0, record_every=a.record_every)
    t = ro.t.numpy()
    R2 = (ro.R.double() ** 2).cpu().numpy() * a.N
    u2 = (ro.u.double() ** 2).cpu().numpy() * a.N
    return t, R2, u2


_trap = getattr(np, "trapezoid", None) or np.trapz


def summarize(name, t, R2, u2, **extra):
    m = R2.mean(0)
    hit = np.nonzero(m < a.hit)[0]
    fl = t >= a.T - 100
    ell = R2 + a.lam * u2  # per-trajectory running cost
    ell_floor = ell[:, fl].mean()
    exc = _trap(ell - ell_floor, t, axis=1)  # transient area, T-independent once settled
    keep = np.r_[np.nonzero(t < 20)[0], np.nonzero(t >= 20)[0][::20]]
    res = dict(name=name, J_T=float(_trap(ell, t, axis=1).mean() / (t[-1] - t[0])), NR2_T=float(R2.mean()),
               A=float(exc.mean()), A_se=float(exc.std() / math.sqrt(len(exc))), A_traj=exc.tolist(),
               A_R2=float(_trap(R2 - R2[:, fl].mean(), t, axis=1).mean()),
               A_u2=float(_trap(u2 - u2[:, fl].mean(), t, axis=1).mean()), floor_J=float(ell_floor),
               A_early=float(_trap((ell - ell_floor)[:, t < a.t_split], t[t < a.t_split], axis=1).mean()),
               A_late=float(_trap((ell - ell_floor)[:, t >= a.t_split - 1e-9], t[t >= a.t_split - 1e-9], axis=1).mean()),
               t_hit=float(t[hit[0]]) if len(hit) else None, floor_NR2=float(R2[:, fl].mean()),
               floor_NR2_se=float(R2[:, fl].mean(1).std() / math.sqrt(R2.shape[0])),
               floor_Nu2=float(u2[:, fl].mean()), t=t[keep].tolist(), NR2_curve=m[keep].tolist(),
               Nu2_curve=u2.mean(0)[keep].tolist(), **extra)
    print(f"[{time.time() - t0:.0f}s] {name:28s} J_T={res['J_T']:9.3f}  A={res['A']:8.2f}±{res['A_se']:.2f}  t_hit={res['t_hit']}  "
          f"floor N<R2>={res['floor_NR2']:.4f}±{res['floor_NR2_se']:.4f}", file=sys.stderr, flush=True)
    return res


def load_stat(d):
    ra = json.loads((Path(d) / "args.json").read_text())
    if ra.get("arch") == "gru":
        c = C.AdaptiveGRU(m=ra["m"], hidden=ra["gru_hidden"], tau_min=2 * ra["dt"], tau_max=2 * T0,
                          every=ra["gru_every"], dtype=DT)
        c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
        return (c, ra)
    if ra.get("blend"):
        z = (0.0, [0.0] * ra["m"], [1.0] * ra["m"])
        c = C.BlendedLinear(z, z, tau_min=2 * ra["dt"], tau_max=2 * T0, dtype=DT)
        c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
        return (c, ra) if True else c
    c = C.NeuralDelay(m=ra["m"], hidden=tuple(h for h in ra["hidden"] if h > 0), tau_init=np.linspace(0.25, 1, ra["m"]) * T0,
                      tau_min=2 * ra["dt"], tau_max=2 * T0, u_max=2.0, dtype=DT)
    c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
    return c, ra


def load_h2_linear4():
    L = [r for r in json.loads(Path(a.h2_json).read_text()) if r["kind"] == "linear4" and r.get("feasible", True)
         and abs(r["beta"] - beta) < 1e-6 and abs(r["lam"] - a.lam) < 1e-9][0]
    c = C.NeuralDelay(m=len(L["a"]), hidden=(), tau_min=2 * 0.02, tau_max=2 * T0, u_max=None, dtype=DT)
    c.mlp[-1].weight.data.zero_()
    c.init_linear(L["a0"], L["a"], L["taus"], mlp_scale=0.0)
    return c


def load_any(spec):
    return load_h2_linear4() if spec == "h2" else load_stat(spec)[0]


out = dict(beta=a.beta, lam=a.lam, N=a.N, T=a.T, n_states=a.n_states, quantiles=a.quantiles, hit=a.hit, plant=plant,
           R_sync=meta["R_final_mean"], results=[])
for d in a.stat:
    c, ra = load_stat(d)
    out["results"].append(summarize(Path(d).name, *run(c), kind="neural", run=str(d), init=ra.get("init", "incoherent")))
for d in a.kur:
    ra = json.loads((Path(d) / "args.json").read_text())
    tau_max = min(ra["tau_max_periods"] * T0, (hl - 6) * bank["dt"])
    c = C.NeuralDelay(m=ra["m"], hidden=tuple(h for h in ra["hidden"] if h > 0), tau_init=np.linspace(0.25, 1, ra["m"]) * T0,
                      tau_min=2 * bank["dt"], tau_max=tau_max, u_max=ra["u_max"], dtype=DT)
    c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
    out["results"].append(summarize(Path(d).name, *run(c), kind="neural", run=str(d), init="train.py"))
for sw in a.switched:
    big, small, theta = sw[0], sw[1], float(sw[2])
    width = float(sw[3]) if len(sw) > 3 else 0.5
    c = C.AmplitudeSwitched(load_any(big), load_any(small), theta=theta, width=width)
    nm = f"sw[{Path(big).name}|{Path(small).name}|{theta:g}|{width:g}]"
    out["results"].append(summarize(nm, *run(c), kind="switched", big=big, small=small, theta=theta, width=width))
for js, nm in a.dfsched:
    D = json.loads(Path(js).read_text())
    iw = int(np.argmin(np.abs(np.array(D["omegas"]) - 1.0)))
    c0 = [c for c in D["controllers"] if c["name"] == nm][0]
    c = C.DFScheduled(D["amps"], c0["N_re"][iw], c0["N_im"][iw], saturate=False, quarter=a.q_delay)
    out["results"].append(summarize(f"dfs[{nm}|d={a.q_delay:.2f}]", *run(c), kind="dfsched", source=js, src_name=nm))
for theta, width in a.dfsched_theory:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lqg_bound as Q
    r = Q.lqg(a.lam, beta)
    n_small = complex(r["k_D"] + r["k_c"] / (1j - r["k_pole"]))
    Kt = json.loads((Path(__file__).resolve().parents[1] / "runs" / "oa_transient_bound.json").read_text())["best_lin_K"]
    n_large = complex(-Kt[0] + 1j * Kt[1]) * complex(math.cos(beta), -math.sin(beta))
    amps = np.logspace(-3, 0.3, 67)
    w = 1 / (1 + np.exp(-np.log(amps / theta) / width))
    ph_s = np.angle(n_small)
    dph = (np.angle(n_large) - ph_s + np.pi) % (2 * np.pi) - np.pi
    Nz = np.exp((1 - w) * np.log(abs(n_small)) + w * np.log(abs(n_large)) + 1j * (ph_s + w * dph))
    c = C.DFScheduled(amps, Nz.real, Nz.imag, saturate=True, quarter=a.q_delay)
    out["results"].append(summarize(f"dfs[theory|{theta:g}|{width:g}|d={a.q_delay:.2f}]", *run(c), kind="dfsched_theory",
                                    theta=theta, width=width, n_small=[n_small.real, n_small.imag],
                                    n_large=[n_large.real, n_large.imag]))
for q in (a.ce_q if a.ce else []):
    S = a.n_states
    kw = dict(dt=0.02, N=a.N, q_mult=q, r_sw=a.ce_rsw)
    c = C.CertaintyEquivalence(betas=torch.full((S, 1), beta, dtype=DT), **kw)
    out["results"].append(summarize(f"CE oracle q{q:g}", *run(c), kind="ce_oracle", q_mult=q, r_sw=a.ce_rsw))
    for h in a.ce_hazard:
        c = C.CertaintyEquivalence(M=a.ce_M, hazard=h, **kw)
        res = summarize(f"CE M{a.ce_M} q{q:g} h{h:g}", *run(c), kind="ce", M=a.ce_M, q_mult=q, r_sw=a.ce_rsw, hazard=h)
        err = torch.angle(torch.polar(torch.ones_like(c.beta_hat), c.beta_hat - beta)).abs() * 180 / math.pi
        res["beta_hat_err_deg_end"] = err.tolist()
        out["results"].append(res)
        if a.ce_joint:
            lo, hi, n = a.ce_joint
            grid = np.linspace(lo, hi, int(n)).tolist()
            c = C.CertaintyEquivalence(M=a.ce_M, hazard=h, w0_grid=grid, **kw)
            res = summarize(f"CE joint M{a.ce_M}x{int(n)} q{q:g} h{h:g}", *run(c), kind="ce_joint", M=a.ce_M,
                            q_mult=q, r_sw=a.ce_rsw, hazard=h, w0_grid=grid)
            err = torch.angle(torch.polar(torch.ones_like(c.beta_hat), c.beta_hat - beta)).abs() * 180 / math.pi
            res["beta_hat_err_deg_end"] = err.tolist()
            res["w0_hat_end"] = c.w0_hat.tolist()
            out["results"].append(res)
        if a.ce_matched:
            from scipy.linalg import solve_continuous_are
            mu = a.K / 2 - a.Delta
            Am = np.array([[mu, -a.w0], [a.w0, mu]])
            Bm = 0.5 * np.array([[1.0], [0.0]])  # beta = 0 frame
            k_lqr = (Bm.T @ solve_continuous_are(Am, Bm, np.eye(2), np.array([[a.lam]])) / a.lam).ravel()
            c = C.CertaintyEquivalence(M=a.ce_M, hazard=h, w0=a.w0, Delta=a.Delta, K=a.K,
                                       k_lqr=tuple(k_lqr), **kw)
            res = summarize(f"CE matched M{a.ce_M} q{q:g} h{h:g}", *run(c), kind="ce_matched", M=a.ce_M, q_mult=q,
                            r_sw=a.ce_rsw, hazard=h, k_lqr=k_lqr.tolist())
            err = torch.angle(torch.polar(torch.ones_like(c.beta_hat), c.beta_hat - beta)).abs() * 180 / math.pi
            res["beta_hat_err_deg_end"] = err.tolist()
            out["results"].append(res)
if a.h2_json:
    lin = [L for L in json.loads(Path(a.h2_json).read_text())
           if L.get("feasible", True) and abs(L["beta"] - beta) < 1e-6 and abs(L["lam"] - a.lam) < 1e-9
           and L["kind"] in a.h2_kinds]
    if lin:
        m = max(1, max(len(L["a"]) for L in lin))
        G = np.array([[L["a0"], *L["a"], *[0.0] * (m - len(L["a"]))] for L in lin])
        Tz = np.array([[*L["taus"], *[1.0] * (m - len(L["taus"]))] for L in lin])
        n, S = len(lin), a.n_states
        c = C.LinearDelay(torch.tensor(np.tile(G, (S, 1))), torch.tensor(np.tile(Tz, (S, 1))))
        t, R2, u2 = run(c, repeat=n)
        for j, L in enumerate(lin):
            out["results"].append(summarize(f"H2-opt {L['kind']}", t, R2[j::n], u2[j::n], kind="h2_" + L["kind"],
                                            a0=L["a0"], a=L["a"], taus=L["taus"], theory_NR2=L["NR2"]))
Path(a.out).write_text(json.dumps(out))
print("wrote", a.out, file=sys.stderr)
