"""Finite-N fluctuation check of the linear-noise (H2) theory.

Starts from i.i.d. uniform phases (no memory of synchrony), applies fixed linear
delayed mean-field feedback and compares the time-averaged N<R^2> on
[t_skip, T) with the H2 integral of scripts/h2_opt.py (mu = K/2 - Delta).
Knobs to isolate deviations: N, dt, random vs quantile frequencies, K.

    python scripts/noise_check.py --N 2000 --gains 4 1 --pyragas 1.75:1.5708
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
from desync import presets, simulate  # noqa: E402
from desync import controllers as C  # noqa: E402
import h2_opt as H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=2000)
ap.add_argument("--dt", type=float, default=0.02)
ap.add_argument("--K", type=float, default=0.2)
ap.add_argument("--beta", type=float, default=0.0, help="units of pi")
ap.add_argument("--random-freq", action="store_true")
ap.add_argument("--gains", type=float, nargs="*", default=[], help="proportional u = -g X")
ap.add_argument("--pyragas", nargs="*", default=[], help="k:tau")
ap.add_argument("--n-states", type=int, default=16)
ap.add_argument("--T", type=float, default=400.0)
ap.add_argument("--t-skip", type=float, default=100.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cpu")
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = torch.device(a.device)
DT = torch.float64 if a.device == "cpu" else torch.float32

lin = [("prop", -g, [], []) for g in a.gains]
for s in a.pyragas:
    k, tau = map(float, s.split(":"))
    lin.append(("pyragas", -k, [k], [tau]))
n, S = len(lin), a.n_states
m = max(1, max(len(L[2]) for L in lin))
G = np.array([[L[1], *L[2], *[0.0] * (m - len(L[2]))] for L in lin])
Tz = np.array([[*L[3], *[1.0] * (m - len(L[3]))] for L in lin])
B = S * n
gen = torch.Generator().manual_seed(a.seed)
sysm, info = presets.make_system("kuramoto", B, a.N, dt=a.dt, K=a.K, beta=a.beta * math.pi,
                                 quantiles=not a.random_freq, generator=gen, dtype=DT, device=dev)
ctrl = C.LinearDelay(torch.tensor(np.tile(G, (S, 1))), torch.tensor(np.tile(Tz, (S, 1))))
sim = simulate.Simulator(sysm, ctrl.to(dev), dt=a.dt, max_delay=float(Tz.max()) + 5 * a.dt)
x = sysm.init_state(generator=gen) if dev.type == "cpu" else sysm.init_state().to(dev)
sim.load_history(torch.zeros(B, sim.hist.L, dtype=x.dtype, device=dev))
t0 = time.time()
with torch.no_grad():
    _, ro = sim.run(x, a.T, t_skip=a.t_skip, record_every=25)
R2 = ro.terms["R2"].double().cpu().numpy() * a.N
u2 = ro.terms["u2"].double().cpu().numpy() * a.N
t = ro.t.numpy()
R2t = (ro.R.double() ** 2).cpu().numpy() * a.N
H.MU = a.K / 2 - H.DELTA
res = []
for j, L in enumerate(lin):
    v = R2[j::n]
    th = H.h2_cost(L[1], L[2], L[3], a.beta * math.pi) 
    half = t >= 0.5 * (a.t_skip + a.T)
    r = dict(kind=L[0], a0=L[1], a=L[2], taus=L[3], NR2=float(v.mean()), NR2_se=float(v.std() / math.sqrt(S)),
             NR2_2nd_half=float(R2t[j::n][:, half].mean()), Nu2=float(u2[j::n].mean()),
             theory_NR2=th[0], theory_Nu2=th[1])
    res.append(r)
    print(f"{a.tag:>14} {L[0]:8s} a0={L[1]:+.2f} N<R2>={r['NR2']:.4f}±{r['NR2_se']:.4f} "
          f"(2nd half {r['NR2_2nd_half']:.4f})  theory {th[0]:.4f}  ratio {r['NR2'] / th[0]:.3f}", flush=True)
print(f"  [{time.time() - t0:.0f}s]", flush=True)
Path("runs/noise_check").mkdir(parents=True, exist_ok=True)
Path(f"runs/noise_check/{a.tag or 'run'}.json").write_text(json.dumps(dict(args=vars(a), results=res), indent=1))
