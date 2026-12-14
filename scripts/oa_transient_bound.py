"""Deterministic transient bound in the OA limit (N -> infinity).

From the synchronized OA state |z| = sqrt(1 - 2 Delta / K), all initial phases,
minimize A = N * int_0^T (|z|^2 + lam u^2) dt subject to the exact OA equation
    dz/dt = (-Delta + i w0) z + K/2 (z - |z|^2 z) + 1/2 (H - conj(H) z^2),  H = u e^{i beta}
with |u| <= u_max. Rotating z -> z e^{-i beta} removes beta, so the phase-averaged
A does not depend on beta. Computed here:
  1. full-state LQR gain (CARE), saturated as u_max tanh(u / u_max) like the networks
  2. best saturated full-state linear feedback u = -u_max tanh(k . (Re z, Im z) / u_max)
  3. open-loop optimum per initial phase = optimum over ALL (nonlinear) state
     feedback, since the problem is deterministic (lower bound for any controller)

    python scripts/oa_transient_bound.py --out runs/oa_transient_bound.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lqg_bound as LQ  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--umax", type=float, default=2.0)
ap.add_argument("--N", type=int, default=2000)
ap.add_argument("--T", type=float, default=25.0)
ap.add_argument("--dt", type=float, default=0.01)
ap.add_argument("--nph", type=int, default=24)
ap.add_argument("--iters", type=int, default=900)
ap.add_argument("--lr", type=float, default=0.015)
ap.add_argument("--out", default="runs/oa_transient_bound.json")
a = ap.parse_args()
torch.set_num_threads(1)
D, W0, K = 0.05, 1.0, 0.2
n = int(round(a.T / a.dt))
psi = torch.linspace(0, 2 * math.pi, a.nph + 1, dtype=torch.float64)[:-1]
z0 = math.sqrt(1 - 2 * D / K) * torch.exp(1j * psi)


def f(z, u):  # beta = 0 frame
    return (-D + 1j * W0) * z + K / 2 * (z - z.abs() ** 2 * z) + 0.5 * (u - u * z * z)


def rollout(policy):
    """Heun; policy(k, z) -> pre-saturation u. Returns phase-averaged A and A per phase."""
    z = z0.clone()
    J = torch.zeros(a.nph, dtype=torch.float64)
    for k in range(n):
        u = a.umax * torch.tanh(policy(k, z) / a.umax) if a.umax else policy(k, z)
        k1 = f(z, u)
        z2 = z + a.dt * k1
        J = J + a.dt * 0.5 * (z.abs() ** 2 + z2.abs() ** 2 + 2 * a.lam * u ** 2)
        z = z + a.dt / 2 * (k1 + f(z2, u))
    return a.N * J.mean(), a.N * J


def lin(kv):
    return lambda k, z: -(kv[0] * z.real + kv[1] * z.imag)


out = dict(lam=a.lam, umax=a.umax, N=a.N, T=a.T, dt=a.dt, nph=a.nph)
with torch.no_grad():
    Kc = np.array(LQ.lqg(a.lam, 0.0)["Kc"])
    out["lqr_K"] = Kc.tolist()
    out["A_lqr_sat"] = float(rollout(lin(Kc))[0])
    res = minimize(lambda p: float(rollout(lin(p))[0]), Kc, method="Nelder-Mead",
                   options=dict(xatol=1e-3, fatol=0.2, maxiter=300))
    out["best_lin_K"] = res.x.tolist()
    out["A_best_lin_sat"] = float(res.fun)
print(f"saturated LQR A = {out['A_lqr_sat']:.1f};  best saturated linear A = {out['A_best_lin_sat']:.1f} "
      f"K = {np.round(res.x, 3)}", flush=True)

# open-loop optimum, warm-started from the best linear controller's control signal
with torch.no_grad():
    W = torch.zeros(a.nph, n, dtype=torch.float64)
    pol = lin(res.x)

    def rec(k, z):
        u = pol(k, z)
        W[:, k] = u  # rollout applies the same u_max tanh(./u_max) saturation
        return u
    rollout(rec)
w = W.clone().requires_grad_(True)
opt = torch.optim.Adam([w], lr=a.lr)
best, hist = float("inf"), []
for it in range(a.iters + 1):
    opt.zero_grad()
    A, _ = rollout(lambda k, z: w[:, k])
    if A.item() < best:
        best = A.item()
    if it % 50 == 0:
        hist.append((it, A.item()))
        print(f"it {it:4d}  A = {A.item():.2f}  best {best:.2f}", flush=True)
    if it < a.iters:
        A.backward()
        opt.step()
out["A_openloop"] = best
out["openloop_hist"] = hist
Path(a.out).write_text(json.dumps(out, indent=1))
print("wrote", a.out)
