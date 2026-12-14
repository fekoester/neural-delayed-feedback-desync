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
ap.add_argument("--stat", nargs="*", default=[], help="train_stationary.py run dirs")
ap.add_argument("--kur", nargs="*", default=[], help="train.py run dirs (NeuralDelay)")
ap.add_argument("--h2-json", default=None)
ap.add_argument("--h2-kinds", nargs="*", default=["proportional", "rp", "pyragas", "linear4"])
ap.add_argument("--quantiles", action="store_true", help="quantile frequency grid instead of i.i.d.")
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device(a.device)
DT = torch.float64 if a.device == "cpu" else torch.float32
T0, beta = 2 * math.pi, a.beta * math.pi
t0 = time.time()
bank, meta = ds.sync_bank("kuramoto", a.n_states, a.N, T_trans=600.0, max_delay=2 * T0 + 5 * 0.02,
                          quantiles=a.quantiles, device=dev, dtype=DT, seed=7)
bank["over"] = dict(bank["over"], beta=beta)
print(f"bank ready: R = {meta['R_final_mean']:.3f} [{time.time() - t0:.0f}s]", file=sys.stderr, flush=True)
hl = bank["X_hist"].shape[1]
idx = torch.arange(a.n_states)


def run(ctrl, repeat=None):
    sysm, info, x, Xh, Zh = ds.load_bank(bank, idx=idx, repeat=repeat, device=dev, dtype=DT)
    sim = simulate.Simulator(sysm, ctrl.to(dev), dt=info["dt"], max_delay=(Xh.shape[1] - 5) * info["dt"])
    sim.load_history(Xh, Zh)
    with torch.no_grad():
        _, ro = sim.run(x, a.T, t_skip=0.0, record_every=25)
    t = ro.t.numpy()
    R2 = (ro.R.double() ** 2).cpu().numpy() * a.N
    u2 = (ro.u.double() ** 2).cpu().numpy() * a.N
    return t, R2, u2


def summarize(name, t, R2, u2, **extra):
    m = R2.mean(0)
    hit = np.nonzero(m < a.hit)[0]
    fl = t >= a.T - 100
    res = dict(name=name, J_T=float((R2 + a.lam * u2).mean()), NR2_T=float(R2.mean()),
               t_hit=float(t[hit[0]]) if len(hit) else None, floor_NR2=float(R2[:, fl].mean()),
               floor_NR2_se=float(R2[:, fl].mean(1).std() / math.sqrt(R2.shape[0])),
               floor_Nu2=float(u2[:, fl].mean()), t=t[::4].tolist(), NR2_curve=m[::4].tolist(), **extra)
    print(f"[{time.time() - t0:.0f}s] {name:28s} J_T={res['J_T']:9.3f}  t_hit={res['t_hit']}  "
          f"floor N<R2>={res['floor_NR2']:.4f}±{res['floor_NR2_se']:.4f}", file=sys.stderr, flush=True)
    return res


out = dict(beta=a.beta, lam=a.lam, N=a.N, T=a.T, n_states=a.n_states, quantiles=a.quantiles, hit=a.hit, results=[])
for d in a.stat:
    ra = json.loads((Path(d) / "args.json").read_text())
    c = C.NeuralDelay(m=ra["m"], hidden=tuple(ra["hidden"]), tau_init=np.linspace(0.25, 1, ra["m"]) * T0,
                      tau_min=2 * ra["dt"], tau_max=2 * T0, u_max=2.0, dtype=DT)
    c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
    out["results"].append(summarize(Path(d).name, *run(c), kind="neural", run=str(d), init=ra.get("init", "incoherent")))
for d in a.kur:
    ra = json.loads((Path(d) / "args.json").read_text())
    tau_max = min(ra["tau_max_periods"] * T0, (hl - 6) * bank["dt"])
    c = C.NeuralDelay(m=ra["m"], hidden=tuple(ra["hidden"]), tau_init=np.linspace(0.25, 1, ra["m"]) * T0,
                      tau_min=2 * bank["dt"], tau_max=tau_max, u_max=ra["u_max"], dtype=DT)
    c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
    out["results"].append(summarize(Path(d).name, *run(c), kind="neural", run=str(d), init="train.py"))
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
