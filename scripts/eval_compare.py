#!/usr/bin/env python
"""Head-to-head steady-state evaluation of a trained neural controller, its
linearization at the origin, and a Pyragas gain grid, all on the SAME
synchronized initial states (the run's own evaluation bank, rebuilt from its
args.json and seed), with the same protocol as train.py's eval
(T = eval_T, averages over t in [eval_T/2, eval_T]).

    python scripts/eval_compare.py runs/kur_n2000 --gains 0.25 0.5 1 1.5 2 3 \
        --taus 9.425 > runs/kur_n2000/compare.json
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
ap.add_argument("run")
ap.add_argument("--gains", type=float, nargs="+", default=[0.25, 0.5, 1.0, 1.5, 2.0, 3.0])
ap.add_argument("--taus", type=float, nargs="+", default=[1.5 * 2 * math.pi])
ap.add_argument("--n-states", type=int, default=64)
ap.add_argument("--device", default="cuda")
ap.add_argument("--bank-run", default=None,
                help="rebuild the evaluation bank from this run's args.json instead (e.g. to score "
                     "a run trained on a desync bank on the original synchronized states)")
ap.add_argument("--no-neural", action="store_true", help="Pyragas grid only")
ap.add_argument("--no-pyragas", action="store_true")
a = ap.parse_args()
run = Path(a.run)
ra = json.loads((run / "args.json").read_text())
rb = json.loads((Path(a.bank_run or run) / "args.json").read_text())
dev = torch.device(a.device)
DT = getattr(torch, ra["dtype"] or ("float64" if a.device == "cpu" else "float32"))
torch.manual_seed(ra["seed"])

_, info0 = presets.make_system(rb["system"], 1, rb["N"])
period = info0.get("period") or 2 * math.pi
tau_max_b = rb["tau_max_periods"] * period
if rb["bank"]:
    bank = torch.load(rb["bank"], weights_only=False)
else:
    bank, _ = ds.sync_bank(rb["system"], rb["bank_size"], rb["N"], T_trans=600.0,
                           max_delay=tau_max_b + 5 * info0["dt"], device=dev, dtype=DT)
# controller geometry exactly as in the run's own train.py (its own bank's history)
tau_max = ra["tau_max_periods"] * period
if ra["bank"] and Path(ra["bank"]).exists():
    hl = torch.load(ra["bank"], weights_only=False)["X_hist"].shape[1]
else:
    hl = bank["X_hist"].shape[1]
tau_max = min(tau_max, (hl - 6) * bank["dt"])
idx = torch.arange(min(bank["state"].shape[0], a.n_states))
S = len(idx)

ctrl = C.NeuralDelay(m=ra["m"], hidden=tuple(ra["hidden"]),
                     tau_init=np.linspace(0.25, 1.0, ra["m"]) * period,
                     tau_min=2 * bank["dt"], tau_max=tau_max, u_max=ra["u_max"], dtype=DT)
ctrl.load_state_dict(torch.load(run / "ctrl.pt", map_location="cpu", weights_only=False))
ctrl = ctrl.to(dev)
a0, av, tv = st.linearize_controller(ctrl)
lin = C.LinearDelay(np.r_[a0, av], tv).to(dev)


def evaluate(controller, repeat=None):
    sysm, info, x, Xh, Zh = ds.load_bank(bank, idx=idx, repeat=repeat, device=dev, dtype=DT)
    sim = simulate.Simulator(sysm, controller, dt=info["dt"],
                             max_delay=(Xh.shape[1] - 5) * info["dt"])
    sim.load_history(Xh, Zh)
    with torch.no_grad():
        _, ro = sim.run(x, ra["eval_T"], t_skip=ra["eval_T"] / 2, record_every=50)
    return ro.terms["R2"].double().cpu(), ro.terms["u2"].double().cpu(), info


def summary(R2, u2, N):
    se = lambda v: float(v.std() / math.sqrt(len(v)))
    return dict(NR2=float(N * R2.mean()), NR2_se=N * se(R2),
                Nu2=float(N * u2.mean()), Nu2_se=N * se(u2))


N = rb["N"]
out = dict(run=str(run), bank_run=str(a.bank_run or run), N=N, n_states=S, eval_T=ra["eval_T"],
           results=[])
t0 = time.time()
for name, c in ([] if a.no_neural else [("neural", ctrl), ("neural_linearized", lin)]):
    R2, u2, info = evaluate(c)
    out["results"].append(dict(controller=name, **summary(R2, u2, N)))
    print(f"[{time.time() - t0:.0f}s] {name}: {out['results'][-1]}", file=sys.stderr, flush=True)

p = presets.make_system(rb["system"], 1, rb["N"])[1]["params"]
G = len(a.gains)
for tau in ([] if a.no_pyragas else a.taus):
    gains = torch.tensor(a.gains, dtype=torch.float64).repeat(S)  # b = s*G + g
    py = C.Pyragas(gains.to(dev), torch.full_like(gains, tau).to(dev)).to(dev)
    R2, u2, _ = evaluate(py, repeat=G)
    R2, u2 = R2.view(S, G), u2.view(S, G)
    for g, k in enumerate(a.gains):
        A0, As, tt = st.oa_pyragas(p["K"], p["Delta"], p["w0"], k, tau)
        out["results"].append(dict(controller="pyragas", gain=k, tau=tau,
                                   oa_abscissa=st.spectral_abscissa(A0, As, tt, M=30),
                                   **summary(R2[:, g], u2[:, g], N)))
        print(f"[{time.time() - t0:.0f}s] {out['results'][-1]}", file=sys.stderr, flush=True)
print(json.dumps(out, indent=1))
