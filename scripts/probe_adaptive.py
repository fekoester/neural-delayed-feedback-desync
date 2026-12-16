r"""How does the adaptive controller identify beta?  Probe AdaptiveGRU on the OA+noise surrogate.

For a fixed internal state the GRU law is linear, u = g0 X + sum_j g_j X(t - tau_j), so its
instantaneous transfer function at the natural frequency is
    k_eff(t) = g0(t) + sum_j g_j(t) e^{-i w0 tau_j}.
For each beta on a grid we run B replicates from synchrony and record k_eff(t) (replicate mean),
R(t) and u(t). References: the LQG compensator k_LQG(i w0; beta) (optimal near incoherence) and
the transient describing function N_tr = 6.47 exp(i(143.8 deg - beta)) (optimal at large R).

Second experiment (--jump): beta jumps by dbeta at t = T_jump without resetting the controller;
re-identification shows up as k_eff rotating to the new optimum and R returning to the floor.

    python scripts/probe_adaptive.py --run runs/adapt_gru_s0 --out runs/probe_gru_s0.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from desync import controllers as C  # noqa: E402
from desync import simulate  # noqa: E402
from desync.systems import OANoise, _col  # noqa: E402
import h2_opt as H  # noqa: E402
import lqg_bound as Q  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--nbeta", type=int, default=16)
ap.add_argument("--B", type=int, default=16)
ap.add_argument("--T", type=float, default=200.0)
ap.add_argument("--jump-at", type=float, default=100.0)
ap.add_argument("--jumps", type=float, nargs="*", default=[0.5, 1.0], help="dbeta in units of pi")
ap.add_argument("--every", type=int, default=5, help="record every n steps")
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
DT, T0 = torch.float64, 2 * math.pi
ra = json.loads((Path(a.run) / "args.json").read_text())
ctrl = C.AdaptiveGRU(m=ra["m"], hidden=ra["gru_hidden"], tau_min=2 * ra["dt"], tau_max=2 * T0,
                     every=ra["gru_every"], dtype=DT)
ctrl.load_state_dict(torch.load(Path(a.run) / "ctrl.pt", map_location="cpu", weights_only=False))
ctrl.eval()
dt, N, w0 = ra["dt"], ra["N"], H.W0
taus = ctrl.delays().detach()
phase = torch.cat([torch.ones(1, dtype=torch.complex128), torch.exp(-1j * w0 * taus.to(torch.complex128))])

rec = {}
_fwd = ctrl.forward


def fwd(x_now, x_del, t):  # record k_eff after every update
    u = _fwd(x_now, x_del, t)
    if (ctrl.k - 1) % a.every == 0:
        rec.setdefault("k", []).append((ctrl.g.detach().to(torch.complex128) @ phase).numpy())
    return u


ctrl.forward = fwd
gen = torch.Generator().manual_seed(a.seed)


def simulate_beta(b0, jump=None):
    rec.clear()
    sysm = OANoise(a.B, w0, H.DELTA, 0.2, N, beta=b0 * math.pi, dtype=DT)
    sim = simulate.Simulator(sysm, ctrl, dt=dt, generator=gen, max_delay=2 * T0 + 5 * dt)
    with torch.no_grad():
        z = sysm.init_state(generator=gen)
        z = sim.warmup(z, 2 * T0 + 10 * dt)
        z = z[0] if isinstance(z, tuple) else z
        if jump is None:
            _, ro = sim.run(z, a.T, record_every=a.every)
            R, u, t = ro.R, ro.u, ro.t
        else:
            z, ro1 = sim.run(z, a.jump_at, record_every=a.every)
            sysm.beta = _col((b0 + jump) * math.pi, a.B, DT, "cpu")
            reset, ctrl.reset = ctrl.reset, (lambda *args, **kw: None)
            try:
                _, ro2 = sim.run(z, a.T - a.jump_at, record_every=a.every)
            finally:
                ctrl.reset = reset
            R, u, t = torch.cat([ro1.R, ro2.R], 1), torch.cat([ro1.u, ro2.u], 1), torch.cat([ro1.t, ro2.t])
    k = np.stack(rec["k"], 1)[:, : len(t)]  # (B, nt)
    NR2 = (R.double() ** 2).numpy() * N
    Nu2 = (u.double() ** 2).numpy() * N
    tt = t.numpy()
    fl = tt >= tt[-1] - 50
    pre = (tt >= a.jump_at - 50) & (tt < a.jump_at) if jump is not None else fl
    return dict(t=tt[::4].tolist(), k_re=k.mean(0)[::4].real.tolist(), k_im=k.mean(0)[::4].imag.tolist(),
                k_end=[float(k[:, fl].mean().real), float(k[:, fl].mean().imag)],
                k_end_sd=float(np.abs(k[:, fl].mean(1) - k[:, fl].mean()).std()),
                k_pre=[float(k[:, pre].mean().real), float(k[:, pre].mean().imag)],
                NR2=NR2.mean(0)[::4].tolist(), floor_J=float((NR2 + a.lam * Nu2)[:, fl].mean()),
                pre_J=float((NR2 + a.lam * Nu2)[:, pre].mean()))


def k_lqg(b):
    r = Q.lqg(a.lam, b * math.pi)
    k = complex(r["k_D"] + r["k_c"] / (1j * w0 - r["k_pole"]))
    return [k.real, k.imag], float(r["J_lqg"])


out = dict(run=a.run, taus=taus.tolist(), grid=[], jumps=[])
for b in np.arange(a.nbeta) * 2.0 / a.nbeta:
    res = simulate_beta(b)
    kl, Jl = k_lqg(b)
    res.update(beta=float(b), k_lqg=kl, J_lqg=Jl)
    ke = complex(*res["k_end"])
    print(f"beta {b:5.3f} pi | k_eff(end) {abs(ke):5.2f} at {np.degrees(np.angle(ke)):+6.0f} deg "
          f"(sd {res['k_end_sd']:.2f}) | k_LQG {abs(complex(*kl)):5.2f} at {np.degrees(np.angle(complex(*kl))):+6.0f} deg"
          f" | floor N J {res['floor_J']:.3f} vs LQG {Jl:.3f}", flush=True)
    out["grid"].append(res)
for db in a.jumps:
    for b in [0.0, 0.5, 1.0, 1.5]:
        res = simulate_beta(b, jump=db)
        res.update(beta=b, dbeta=db)
        k1, k2 = complex(*res["k_pre"]), complex(*res["k_end"])
        print(f"jump {b:.2f} -> {b + db:.2f} pi | k_eff {np.degrees(np.angle(k1)):+5.0f} -> {np.degrees(np.angle(k2)):+5.0f} deg"
              f" | floor N J before {res['pre_J']:.3f} after {res['floor_J']:.3f}", flush=True)
        out["jumps"].append(res)
Path(a.out).write_text(json.dumps(out))
