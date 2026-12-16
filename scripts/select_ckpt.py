r"""Pick the best training snapshot of a beta-randomized run on a fixed validation batch.

Training with Adam at a fixed learning rate can collapse late (one bad step through an unstable
closed loop), so the last ctrl.pt is not necessarily the best. Every snapshot in runs/<run>/snap
is scored by the same loss as training,
    J = N <R^2 + lam u^2>_{t in [0, T]},
on B trajectories with stratified beta in [0, 2 pi) and fixed noise (seed), from synchrony and
(--incoherent-weight > 0) also from incoherence. The winner is copied to ctrl.pt; the old ctrl.pt
is kept as ctrl_last.pt.

    python scripts/select_ckpt.py runs/adapt_gru_s0
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from desync import controllers as C  # noqa: E402
from desync import simulate  # noqa: E402
from desync.systems import OANoise  # noqa: E402
import h2_opt as H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--B", type=int, default=64)
ap.add_argument("--T", type=float, default=200.0)
ap.add_argument("--min-it", type=int, default=0)
ap.add_argument("--incoherent-weight", type=float, default=0.0,
                help="score = J_sync + w * J_incoherent (both on the same beta grid)")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--dry", action="store_true", help="do not touch ctrl.pt")
a = ap.parse_args()
torch.set_num_threads(a.threads)
DT, T0 = torch.float64, 2 * math.pi
run = Path(a.run)
ra = json.loads((run / "args.json").read_text())


def build():
    if ra.get("arch") == "gru":
        return C.AdaptiveGRU(m=ra["m"], hidden=ra["gru_hidden"], tau_min=2 * ra["dt"], tau_max=2 * T0,
                             every=ra["gru_every"], dtype=DT)
    return C.NeuralDelay(m=ra["m"], hidden=tuple(h for h in ra["hidden"] if h > 0), tau_min=2 * ra["dt"],
                         tau_max=2 * T0, u_max=2.0, dtype=DT)


def score(ctrl, mode):
    gen = torch.Generator().manual_seed(1234)
    bb = math.pi * 2 * (torch.arange(a.B, dtype=DT) + 0.5) / a.B
    sysm = OANoise(a.B, H.W0, H.DELTA, 0.2, ra["N"], beta=bb, dtype=DT)
    sim = simulate.Simulator(sysm, ctrl, dt=ra["dt"], generator=gen, max_delay=2 * T0 + 5 * ra["dt"])
    with torch.no_grad():
        if mode == "sync":
            z0 = sysm.init_state(generator=gen)
            z0 = sim.warmup(z0, 2 * T0 + 10 * ra["dt"])
            z0 = z0[0] if isinstance(z0, tuple) else z0
        else:
            z0 = torch.complex(torch.randn(a.B, generator=gen, dtype=DT), torch.randn(a.B, generator=gen, dtype=DT))
            z0 = z0 * math.sqrt(0.5 / ra["N"])
            sim.load_history(torch.zeros(a.B, sim.hist.L, dtype=DT), None)
        _, ro = sim.run(z0, a.T, t_skip=0.0, record=False)
    Li = ra["N"] * (ro.terms["R2"] + ra["lam"] * ro.terms["u2"])
    return float(Li.mean()), float(Li.max())


snaps = sorted((run / "snap").glob("ctrl_it*.pt"), key=lambda p: int(p.stem[7:]))
snaps = [p for p in snaps if int(p.stem[7:]) >= a.min_it]
res = []
for p in snaps:
    ctrl = build()
    ctrl.load_state_dict(torch.load(p, map_location="cpu", weights_only=False))
    js, jmax = score(ctrl, "sync")
    ji = score(ctrl, "incoherent")[0] if a.incoherent_weight > 0 else 0.0
    s = js + a.incoherent_weight * ji
    res.append(dict(it=int(p.stem[7:]), J_sync=js, J_sync_max=jmax, J_inc=ji, score=s))
    print(f"{run.name} it {res[-1]['it']:4d}: J_sync {js:8.2f} (worst beta {jmax:8.1f})  J_inc {ji:7.3f}  score {s:8.2f}",
          flush=True)
best = min(res, key=lambda r: r["score"])
print(f"{run.name}: best it {best['it']} score {best['score']:.2f}", flush=True)
(run / "select.json").write_text(json.dumps(dict(best=best, all=res, B=a.B, T=a.T, incoherent_weight=a.incoherent_weight)))
if not a.dry:
    if not (run / "ctrl_last.pt").exists():
        shutil.copy(run / "ctrl.pt", run / "ctrl_last.pt")
    shutil.copy(run / "snap" / f"ctrl_it{best['it']}.pt", run / "ctrl.pt")
