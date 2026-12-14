#!/usr/bin/env python
r"""Train a neural delayed-feedback controller u = f_phi(X(t), X(t - tau_1..m))
by backprop through the closed-loop simulator (truncated BPTT), delays learned.

Loss per episode (from a synchronized state, control switched on at t = 0):
    L = < R^2 >_t + lambda < u^2 >_t        (batch mean)

Diagnostics every `log_every` iterations:
  * learned delays tau_i
  * Jacobian of f_phi at the origin (a0, a_i) -- the only part entering the
    linear stability of R = 0 -- and the OA spectral abscissa it implies
    (stability.py), i.e. whether the learned law linearly stabilizes incoherence.

Example:
  python scripts/train.py --system ott_antonsen --iters 300           # CPU, minutes
  python scripts/train.py --system kuramoto --bank data/full/bank_kuramoto.pt \
         --device cuda --iters 2000 --batch 32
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
from desync import presets, simulate  # noqa: E402
from desync import stability as st  # noqa: E402
from desync.graphed import SegmentRollout, StatefulSegment, segment_weights  # noqa: E402

GRAPH_PARAMS = {"kuramoto": ("omega", "K", "beta"),
                "ott_antonsen": ("w0", "K", "Delta", "beta")}


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ott_antonsen")
    ap.add_argument("--bank", default=None, help="sync bank .pt (default: build one)")
    ap.add_argument("--bank-size", type=int, default=64)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--T", type=float, default=150.0, help="episode length")
    ap.add_argument("--t-skip", type=float, default=0.0)
    ap.add_argument("--tbptt", type=int, default=500, help="steps per BPTT segment")
    ap.add_argument("--lam", type=float, default=0.1, help="energy weight lambda")
    ap.add_argument("--m", type=int, default=4, help="number of delays")
    ap.add_argument("--hidden", type=int, nargs="*", default=[64, 64])
    ap.add_argument("--tau-max-periods", type=float, default=2.0)
    ap.add_argument("--u-max", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-tau", type=float, default=1e-2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default=None, choices=["float32", "float64"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-T", type=float, default=400.0)
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--graph", action="store_true",
                    help="capture each TBPTT segment (fwd+bwd) as a CUDA/HIP graph "
                         "(desync/graphed.py); on CPU runs the same functional path eagerly")
    ap.add_argument("--no-capture", action="store_true",
                    help="with --graph: run the functional segment eagerly (no graph capture)")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/ckpt.pt")
    ap.add_argument("--init-pyragas", type=float, nargs=2, default=None, metavar=("K", "TAU_PERIODS"),
                    help="start from Pyragas u = K[X(t - tau) - X(t)], tau = TAU_PERIODS * T0: "
                         "the delay nearest tau is moved onto it, the MLP output is shrunk")
    ap.add_argument("--init-ckpt", default=None, help="start from this ctrl.pt (weights only)")
    ap.add_argument("--beta", type=float, default=None,
                    help="actuation phase (units of pi): H_u = u e^{i beta}; overrides the bank's")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop training after this wall time (then evaluate)")
    return ap.parse_args()


def linear_report(ctrl, info):
    """Jacobian at the origin + OA spectral abscissa of the linearization."""
    a0, a, taus = st.linearize_controller(ctrl)
    p = info["params"]
    out = dict(a0=float(a0), a=a.tolist(), taus=taus.tolist())
    if "Delta" in p:  # Lorentzian population: OA linear theory applies
        A0, As, tt = st.oa_real_feedback(p["K"], p["Delta"], p["w0"], a0, a, taus,
                                         p.get("beta", 0.0))
        out["oa_abscissa"] = st.spectral_abscissa(A0, As, tt, M=30)
        out["oa_abscissa_free"] = p["K"] / 2 - p["Delta"]
    return out


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    DT = getattr(torch, a.dtype or ("float64" if a.device == "cpu" else "float32"))
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "args.json").write_text(json.dumps(vars(a), indent=2))

    # ---------------------------------------------------------------- bank
    sys_over = {} if a.beta is None else dict(beta=a.beta * math.pi)
    _, info0 = presets.make_system(a.system, 1, a.N, **sys_over)
    period = info0.get("period") or 2 * math.pi
    tau_max = a.tau_max_periods * period
    if a.bank:
        bank = torch.load(a.bank, weights_only=False)
    else:
        print(f"building sync bank ({a.bank_size} states) ...", flush=True)
        bank, _ = ds.sync_bank(a.system, a.bank_size, a.N, T_trans=600.0,
                               max_delay=tau_max + 5 * info0["dt"], device=dev, dtype=DT)
    bank["over"] = dict(bank.get("over") or {}, **sys_over)  # load_bank passes it to make_system
    n_bank = bank["state"].shape[0]
    hist_len = bank["X_hist"].shape[1]
    if (hist_len - 6) * bank["dt"] < tau_max:
        tau_max = (hist_len - 6) * bank["dt"]
        print(f"tau_max clipped to bank history: {tau_max:.2f}")

    # ---------------------------------------------------------- controller
    tau_init = np.linspace(0.25, 1.0, a.m) * period
    ctrl = C.NeuralDelay(m=a.m, hidden=tuple(a.hidden), tau_init=tau_init,
                         tau_min=2 * bank["dt"], tau_max=tau_max,
                         u_max=a.u_max, dtype=DT).to(dev)
    with torch.no_grad():  # small random linear part so gradients flow from step 0
        ctrl.lin.normal_(0, 0.05)
    if a.init_pyragas:
        k, tp = a.init_pyragas
        taus0 = tau_init.copy()
        j = int(np.argmin(abs(taus0 - tp * period)))
        taus0[j] = tp * period
        lin0 = np.zeros(a.m)
        lin0[j] = k
        ctrl.init_linear(-k, lin0, taus0)
    if a.init_ckpt:
        ctrl.load_state_dict(torch.load(a.init_ckpt, map_location=dev, weights_only=False))
    opt = torch.optim.Adam([
        {"params": [p for n, p in ctrl.named_parameters() if n != "theta"], "lr": a.lr},
        {"params": [ctrl.theta], "lr": a.lr_tau},
    ])

    log, it0 = [], 0
    ck = outdir / "ckpt.pt"
    if a.resume and ck.exists():
        state = torch.load(ck, weights_only=False, map_location=dev)
        ctrl.load_state_dict(state["ctrl"]); opt.load_state_dict(state["opt"])
        it0 = state["it"] + 1
        if (outdir / "log.json").exists():
            log = json.loads((outdir / "log.json").read_text())
        print(f"resumed from it {state['it']}", flush=True)

    def save(it):
        (outdir / "log.json").write_text(json.dumps(log))
        torch.save(ctrl.state_dict(), outdir / "ctrl.pt")
        torch.save(dict(ctrl=ctrl.state_dict(), opt=opt.state_dict(), it=it), ck)

    def report(it, L, R2, u2, gn, extra=""):
        lr = linear_report(ctrl, info0)
        rec = dict(it=it, L=L, R2=R2, u2=u2, grad_norm=float(gn),
                   t=time.time() - t_start, **lr)
        log.append(rec)
        msg = (f"it {it:5d} L {L:.4e} R2 {R2:.4e} u2 {u2:.3e} "
               f"|g| {rec['grad_norm']:.2e} tau {np.round(lr['taus'], 2).tolist()} "
               f"a0 {lr['a0']:+.3f} a {np.round(lr['a'], 3).tolist()}")
        if "oa_abscissa" in lr:
            msg += f" OA-abscissa {lr['oa_abscissa']:+.4f}"
        print(msg + f"  [{rec['t']:.0f}s{extra}]", flush=True)

    t_start = time.time()
    if a.graph:
        it = train_graphed(a, ctrl, opt, bank, n_bank, dev, DT, tau_max, it0, t_start,
                           report, save)
    for it in ([] if a.graph else range(it0, a.iters + 1)):
        if a.max_minutes and time.time() - t_start > 60 * a.max_minutes:
            print(f"time budget reached at it {it}", flush=True)
            save(it - 1)
            break
        idx = torch.randint(0, n_bank, (a.batch,))
        sysm, info, x, Xh, Zh = ds.load_bank(bank, idx=idx, device=dev, dtype=DT)
        sim = simulate.Simulator(sysm, ctrl, dt=info["dt"], differentiable=True,
                                 max_delay=(Xh.shape[1] - 5) * info["dt"])
        sim.load_history(Xh, Zh)
        opt.zero_grad(set_to_none=True)
        tot = {"L": 0.0}

        def cb(seg):
            L = (seg["R2"] + a.lam * seg["u2"]).mean()
            if L.requires_grad:
                L.backward()
            tot["L"] += L.item()

        _, ro = sim.run(x, a.T, t_skip=a.t_skip, tbptt=a.tbptt, segment_callback=cb,
                        record=False)
        gn = torch.nn.utils.clip_grad_norm_(ctrl.parameters(), a.clip)
        opt.step()

        if it % a.log_every == 0 or it == a.iters:
            report(it, tot["L"], float(ro.terms["R2"].mean()), float(ro.terms["u2"].mean()), gn)
            save(it)

    # ---------------------------------------------------------------- eval
    _, info = presets.make_system(a.system, 1, a.N, **sys_over)
    with torch.no_grad():
        idx = torch.arange(min(n_bank, 64))
        sysm, info, x, Xh, Zh = ds.load_bank(bank, idx=idx, device=dev, dtype=DT)
        sim = simulate.Simulator(sysm, ctrl, dt=info["dt"],
                                 max_delay=(Xh.shape[1] - 5) * info["dt"])
        sim.load_history(Xh, Zh)
        _, ro = sim.run(x, a.eval_T, t_skip=a.eval_T / 2, record_every=50)
    ev = dict(R2=float(ro.terms["R2"].mean()), u2=float(ro.terms["u2"].mean()),
              R_final=float(ro.R[:, -10:].mean()), **linear_report(ctrl, info))
    (outdir / "eval.json").write_text(json.dumps(ev, indent=2))
    torch.save(dict(t=ro.t, R=ro.R.cpu(), X=ro.X.cpu(), u=ro.u.cpu()), outdir / "eval_traces.pt")
    print("EVAL", json.dumps(ev), flush=True)


def train_graphed(a, ctrl, opt, bank, n_bank, dev, DT, tau_max, it0, t_start, report, save):
    """Training loop with one captured graph per TBPTT segment (fwd + bwd)."""
    name = bank["name"]
    if name not in GRAPH_PARAMS:
        raise SystemExit(f"--graph not implemented for {name}")
    pnames = GRAPH_PARAMS[name]

    def batch():
        idx = torch.randint(0, n_bank, (a.batch,))
        sysm, info, x, Xh, Zh = ds.load_bank(bank, idx=idx, device=dev, dtype=DT)
        nsc = sysm.noise_scale(info["dt"])
        params = tuple(getattr(sysm, n).contiguous() for n in pnames)
        return sysm, info, x.contiguous(), Xh, nsc, params

    sysm, info, x, Xh, nsc, params = batch()
    dt = info["dt"]
    Lh = SegmentRollout.hist_len(tau_max, dt)
    if Xh.shape[1] < Lh:
        raise SystemExit(f"bank history too short: {Xh.shape[1]} < {Lh}")
    noisy = nsc is not None
    rdt = torch.empty(0, dtype=DT).real.dtype
    nsc_t = (nsc if noisy else torch.zeros(a.batch, 1, dtype=rdt, device=dev)).contiguous()
    n_total = int(round(a.T / dt))
    W = segment_weights(n_total, a.tbptt, int(round(a.t_skip / dt)), rdt, dev)
    inner = SegmentRollout(sysm, ctrl, dt, a.tbptt, Lh, pnames, noisy=noisy)
    # state carried across segments inside the graph (see StatefulSegment docstring)
    seg = StatefulSegment(inner, tuple(x.shape), (a.batch, Lh), x.dtype, dev)
    H = Xh[:, -Lh:].contiguous()
    seg.load(x, H)
    use_graph = dev.type == "cuda" and not a.no_capture
    t0 = time.time()
    if use_graph:
        fn = torch.cuda.make_graphed_callables(
            seg, (W[0].clone(), nsc_t, *(p.clone() for p in params)))
        torch.cuda.synchronize()
        print(f"captured segment graph ({a.tbptt} steps fwd+bwd, {W.shape[0]} segments/episode) "
              f"in {time.time() - t0:.1f}s; peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
              flush=True)
    else:
        fn = seg
    plist = list(ctrl.parameters())
    it = it0
    for it in range(it0, a.iters + 1):
        if a.max_minutes and time.time() - t_start > 60 * a.max_minutes:
            print(f"time budget reached at it {it}", flush=True)
            save(it - 1)
            return it - 1
        ti = time.time()
        if it > it0:
            sysm, info, x, Xh, nsc, params = batch()
            H = Xh[:, -Lh:].contiguous()
            if noisy:
                nsc_t = nsc.contiguous()
        seg.load(x, H)
        opt.zero_grad(set_to_none=True)
        gacc = [torch.zeros_like(p) for p in plist]
        Lsum, R2s, u2s = 0.0, 0.0, 0.0
        for s in range(W.shape[0]):
            R2, u2, _ = fn(W[s], nsc_t, *params)
            L = (R2 + a.lam * u2).mean()
            L.backward()
            # p.grad can alias the graph's static grad buffer (autograd adopts it
            # instead of copying), which the next backward replay overwrites:
            # accumulate into our own tensors instead of across backward calls.
            for g_acc, p in zip(gacc, plist):
                if p.grad is not None:
                    g_acc.add_(p.grad)
                p.grad = None
            Lsum += L.item(); R2s += float(R2.detach().mean()); u2s += float(u2.detach().mean())
        for g_acc, p in zip(gacc, plist):
            p.grad = g_acc
        gn = torch.nn.utils.clip_grad_norm_(ctrl.parameters(), a.clip)
        opt.step()
        if it % a.log_every == 0 or it == a.iters:
            report(it, Lsum, R2s, u2s, gn, extra=f", {time.time() - ti:.2f}s/it")
            save(it)
    return it


if __name__ == "__main__":
    main()
