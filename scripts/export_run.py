#!/usr/bin/env python
"""Print a compact JSON summary of a training run (log subsample, eval
summaries, a few evaluation traces) for plotting elsewhere.

    python scripts/export_run.py runs/kur_n2000 --every 10
"""
import argparse
import glob
import json
from pathlib import Path

import torch


def r(v, d=4):
    if isinstance(v, float):
        return float(f"{v:.{d}g}")
    if isinstance(v, list):
        return [r(x, d) for x in v]
    return v


ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--every", type=int, default=10)
ap.add_argument("--n-traces", type=int, default=3)
ap.add_argument("--r-stride", type=int, default=4, help="eval R samples (1 per time unit) stride")
ap.add_argument("--u-len", type=int, default=41)
a = ap.parse_args()
run = Path(a.run)
keep = ["it", "L", "R2", "u2", "grad_norm", "a0", "a", "taus", "oa_abscissa"]
log = json.loads((run / "log.json").read_text())
log = [{k: r(e[k]) for k in keep if k in e} for e in log if e["it"] % a.every == 0 or e is log[-1]]
evals = {}
for f in sorted(glob.glob(str(run / "eval*.json"))):
    e = json.loads(Path(f).read_text())
    evals[Path(f).stem] = {k: r(v) for k, v in e.items()}
tr = torch.load(run / "eval_traces.pt", weights_only=False)
t = torch.as_tensor(tr["t"]).double()
R, u = tr["R"].double(), tr["u"].double()
out = dict(
    log=log, evals=evals,
    t=r(t[::a.r_stride].tolist()),
    R=[r(R[b, ::a.r_stride].tolist(), 3) for b in range(a.n_traces)],
    R_mean=r(R.mean(0)[::a.r_stride].tolist(), 3),
    t_u=r(t[:a.u_len].tolist()),
    u=[r(u[b, :a.u_len].tolist(), 3) for b in range(2)],
)
print(json.dumps(out, separators=(",", ":")))
