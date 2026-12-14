#!/usr/bin/env python
"""Bank of DESYNCHRONIZED initial states for steady-state training: rebuild a
run's synchronized bank (same args and seed as train.py), switch on Pyragas
u = k[X(t - tau) - X(t)] for T_run, and store the final states with their
measurement histories in the same bank format (ds.load_bank).

Starting episodes here, with a short t_skip, makes the training loss measure
the finite-N steady state instead of the decay transient from synchrony.

    python scripts/make_desync_bank.py --like runs/kur_n2000 --k 1.5 --tau-periods 0.5 \
        --T-run 200 --out data/full/bank_kuramoto_n2000_desync.pt
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desync import controllers as C  # noqa: E402
from desync import datasets as ds  # noqa: E402
from desync import presets, simulate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--like", required=True, help="run dir whose args.json defines the sync bank")
ap.add_argument("--k", type=float, default=1.5)
ap.add_argument("--tau-periods", type=float, default=0.5)
ap.add_argument("--T-run", type=float, default=200.0)
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", required=True)
a = ap.parse_args()
ra = json.loads((Path(a.like) / "args.json").read_text())
dev = torch.device(a.device)
DT = getattr(torch, ra["dtype"] or ("float64" if a.device == "cpu" else "float32"))

_, info0 = presets.make_system(ra["system"], 1, ra["N"])
period = info0.get("period") or 2 * math.pi
max_delay = ra["tau_max_periods"] * period + 5 * info0["dt"]
bank, _ = ds.sync_bank(ra["system"], ra["bank_size"], ra["N"], T_trans=600.0,
                       max_delay=max_delay, device=dev, dtype=DT)
sysm, info, x, Xh, Zh = ds.load_bank(bank, device=dev, dtype=DT)
ctrl = C.Pyragas(a.k, a.tau_periods * period).to(dev)
sim = simulate.Simulator(sysm, ctrl, dt=info["dt"], max_delay=max_delay)
sim.load_history(Xh)
with torch.no_grad():
    x, ro = sim.run(x, a.T_run, t_skip=a.T_run / 2, record_every=50)
Xn = sim.hist.to_tensor()
assert Xn.shape == Xh.shape, (Xn.shape, Xh.shape)
R = ro.R
print(f"R: start {R[:, 0].mean():.3f}, end-window mean {R[:, -20:].mean():.4f}; "
      f"N<R^2> over 2nd half {ra['N'] * float(ro.terms['R2'].mean()):.3f}", flush=True)
out = dict(bank)
out.update(state=x.cpu(), X_hist=Xn.cpu(),
           Z_hist=torch.zeros_like(Zh).cpu(),  # not tracked (real-valued controllers only)
           R_trace=R.cpu(), X_trace=ro.X.cpu(),
           desync=dict(controller="pyragas", k=a.k, tau=a.tau_periods * period, T_run=a.T_run,
                       like=str(a.like)))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
torch.save(out, a.out)
print("wrote", a.out, "states", tuple(x.shape), "history", tuple(Xn.shape))
