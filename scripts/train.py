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
    _, info0 = presets.make_system(a.system, 1, a.N)
    period = info0.get("period") or 2 * math.pi
    tau_max = a.tau_max_periods * period
    if a.bank:
        bank = torch.load(a.bank, weights_only=False)
    else:
        print(f"building sync bank ({a.bank_size} states) ...", flush=True)
        bank, _ = ds.sync_bank(a.system, a.bank_size, a.N, T_trans=600.0,
                               max_delay=tau_max + 5 * info0["dt"], device=dev, dtype=DT)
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
    opt = torch.optim.Adam([
        {"params": [p for n, p in ctrl.named_parameters() if n != "theta"], "lr": a.lr},
        {"params": [ctrl.theta], "lr": a.lr_tau},
    ])

    log = []
    t_start = time.time()
    for it in range(a.iters + 1):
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

        if it % a.log_every == 0:
            lr = linear_report(ctrl, info)
            rec = dict(it=it, L=tot["L"], R2=float(ro.terms["R2"].mean()),
                       u2=float(ro.terms["u2"].mean()), grad_norm=float(gn),
                       t=time.time() - t_start, **lr)
            log.append(rec)
            msg = (f"it {it:5d} L {rec['L']:.4e} R2 {rec['R2']:.4e} u2 {rec['u2']:.3e} "
                   f"|g| {rec['grad_norm']:.2e} tau {np.round(lr['taus'], 2).tolist()} "
                   f"a0 {lr['a0']:+.3f} a {np.round(lr['a'], 3).tolist()}")
            if "oa_abscissa" in lr:
                msg += f" OA-abscissa {lr['oa_abscissa']:+.4f}"
            print(msg + f"  [{rec['t']:.0f}s]", flush=True)
            (outdir / "log.json").write_text(json.dumps(log))
            torch.save(ctrl.state_dict(), outdir / "ctrl.pt")

    # ---------------------------------------------------------------- eval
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


if __name__ == "__main__":
    main()
