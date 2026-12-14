#!/usr/bin/env python
"""Long-horizon (quasi-stationary) evaluation on the same synchronized states
as eval_compare.py. With quenched frequencies the finite-N fluctuations take
~1000 time units to build up after synchrony, so windows like t in [200, 400]
are NOT steady state; this script averages over [t_skip, T] (default
[1500, 2500]) and also reports R^2 in earlier windows to show the drift.

Clean steady state (recommended): --incoherent --random-freq --T 600 --t-skip 100
starts from uniform random phases with i.i.d. Lorentzian frequencies; there the
H2 linear-noise theory is exact (scripts/noise_check.py: ratios 1.00 +- 0.01).

    python scripts/eval_long.py --bank-run runs/kur_n2000 \
        --neural runs/kur_n2000 runs/ss_lam0.03 --linear-json runs/h2_opt.json \
        --pyragas 1.5:3.1416 1.75:1.5708 > runs/eval_long.json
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

ap = argparse.ArgumentParser()
ap.add_argument("--bank-run", default="runs/kur_n2000")
ap.add_argument("--neural", nargs="*", default=[])
ap.add_argument("--linear-json", default=None, help="list of {a0, a, taus, ...} (e.g. h2_opt.py output)")
ap.add_argument("--pyragas", nargs="*", default=[], help="k:tau pairs")
ap.add_argument("--proportional", type=float, nargs="*", default=[], help="gains g: u = -g X(t)")
ap.add_argument("--T", type=float, default=2500.0)
ap.add_argument("--t-skip", type=float, default=1500.0)
ap.add_argument("--n-states", type=int, default=64)
ap.add_argument("--device", default="cuda")
ap.add_argument("--beta", type=float, default=0.0, help="actuation phase in units of pi")
ap.add_argument("--incoherent", action="store_true",
                help="start from i.i.d. uniform phases and zero history instead of the synchronized bank "
                     "(no memory of synchrony -> finite-N fluctuations are stationary from t ~ 1/Delta)")
ap.add_argument("--random-freq", action="store_true",
                help="with --incoherent: i.i.d. Lorentzian frequencies, independent per state "
                     "(the H2 linear-noise theory is exact for these; the quantile grid is ~5-10%% off)")
a = ap.parse_args()
dev = torch.device(a.device)
DT = torch.float32 if a.device != "cpu" else torch.float64
T0 = 2 * math.pi
rb = json.loads((Path(a.bank_run) / "args.json").read_text())
_, info0 = presets.make_system(rb["system"], 1, rb["N"])
p = info0["params"]
bank, _ = ds.sync_bank(rb["system"], min(a.n_states, rb["bank_size"]) if a.incoherent else rb["bank_size"],
                       rb["N"], T_trans=1.0 if a.incoherent else 600.0,
                       max_delay=rb["tau_max_periods"] * T0 + 5 * info0["dt"], device=dev, dtype=DT)
bank["over"] = dict(bank.get("over") or {}, beta=a.beta * math.pi)
if a.incoherent:
    _g = torch.Generator().manual_seed(12345)
    bank["state"] = 2 * math.pi * torch.rand(bank["state"].shape, generator=_g, dtype=bank["state"].dtype)
    bank["X_hist"] = torch.zeros_like(bank["X_hist"])
    bank["Z_hist"] = torch.zeros_like(bank["Z_hist"])
    if a.random_freq:
        from desync import frequencies as fq  # noqa: E402
        bank["omega"] = fq.lorentzian(bank["state"].shape[0], rb["N"], p["w0"], p["Delta"], random=True,
                                      generator=_g, dtype=bank["omega"].dtype)
S, N = min(a.n_states, bank["state"].shape[0]), rb["N"]
idx = torch.arange(S)
edges = [e for e in [0, 25, 50, 100, 200, 400, 700, 1000, 1500, 2500, 4000, 6000] if e <= a.T]


def simulate_(c, repeat=None):
    sysm, info, x, Xh, Zh = ds.load_bank(bank, idx=idx, repeat=repeat, device=dev, dtype=DT)
    sim = simulate.Simulator(sysm, c.to(dev), dt=info["dt"], max_delay=(Xh.shape[1] - 5) * info["dt"])
    sim.load_history(Xh)
    with torch.no_grad():
        _, ro = sim.run(x, a.T, t_skip=a.t_skip, record_every=50)
    t = ro.t.numpy()
    R2t = (ro.R.double() ** 2).cpu().numpy() * N
    wins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (t >= lo) & (t < hi)
        wins.append([lo, hi, R2t[:, m].mean(1)])
    return ro.terms["R2"].double().cpu().numpy() * N, ro.terms["u2"].double().cpu().numpy() * N, wins


def summ(R2, u2, wins, sl=slice(None)):
    se = lambda v: float(v.std() / math.sqrt(len(v)))
    return dict(NR2=float(R2[sl].mean()), NR2_se=se(R2[sl]), Nu2=float(u2[sl].mean()), Nu2_se=se(u2[sl]),
                windows=[[lo, hi, float(v[sl].mean())] for lo, hi, v in wins])


out = dict(bank_run=a.bank_run, beta=a.beta, incoherent=a.incoherent, random_freq=a.random_freq, N=N, n_states=S, T=a.T, t_skip=a.t_skip, results=[])
t0 = time.time()
for run in a.neural:
    ra = json.loads((Path(run) / "args.json").read_text())
    hl = torch.load(ra["bank"], weights_only=False)["X_hist"].shape[1] if ra["bank"] else bank["X_hist"].shape[1]
    tau_max = min(ra["tau_max_periods"] * T0, (hl - 6) * bank["dt"])
    c = C.NeuralDelay(m=ra["m"], hidden=tuple(ra["hidden"]), tau_init=np.linspace(0.25, 1, ra["m"]) * T0,
                      tau_min=2 * bank["dt"], tau_max=tau_max, u_max=ra["u_max"], dtype=DT)
    c.load_state_dict(torch.load(Path(run) / "ctrl.pt", map_location="cpu", weights_only=False))
    a0, av, tv = st.linearize_controller(c)
    res = dict(controller="neural", run=str(run), lam=ra["lam"], a0=float(a0), a=av.tolist(), taus=tv.tolist(),
               **summ(*simulate_(c)))
    out["results"].append(res)
    print(f"[{time.time() - t0:.0f}s] {run}: N<R2>={res['NR2']:.4f} N<u2>={res['Nu2']:.4f}", file=sys.stderr, flush=True)

lin = []
for s in a.pyragas:
    k, tau = map(float, s.split(":"))
    lin.append(dict(kind="pyragas_fixed", lam=None, a0=-k, a=[k], taus=[tau]))
for g in a.proportional:
    lin.append(dict(kind="proportional_fixed", lam=None, a0=-g, a=[], taus=[]))
if a.linear_json:
    for L in json.loads(Path(a.linear_json).read_text()):
        if not L.get("feasible", True) or abs(L.get("beta", 0.0) - a.beta * math.pi) > 1e-6:
            continue
        lin.append(L)
if lin:
    m = max(1, max(len(L["a"]) for L in lin))
    G = np.array([[L["a0"], *L["a"], *[0.0] * (m - len(L["a"]))] for L in lin])
    Tz = np.array([[*L["taus"], *[1.0] * (m - len(L["taus"]))] for L in lin])
    n = len(lin)
    c = C.LinearDelay(torch.tensor(np.tile(G, (S, 1))), torch.tensor(np.tile(Tz, (S, 1))))  # b = s*n + j
    R2, u2, wins = simulate_(c, repeat=n)
    for j, L in enumerate(lin):
        res = dict(controller="linear", **{k: L[k] for k in ("kind", "lam", "a0", "a", "taus")},
                   theory=dict(NR2=L.get("NR2"), Nu2=L.get("Nu2")), **summ(R2, u2, wins, slice(j, None, n)))
        out["results"].append(res)
        print(f"[{time.time() - t0:.0f}s] {L['kind']} lam={L['lam']} a0={L['a0']:.2f}: N<R2>={res['NR2']:.4f} (theory {L.get('NR2')}) "
              f"N<u2>={res['Nu2']:.4f}", file=sys.stderr, flush=True)
print(json.dumps(out, indent=1))
