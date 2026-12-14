"""H2-optimal LINEAR delayed mean-field feedback for the finite-N steady state.

Stationary cost of u = a0 X + sum_i a_i X(t - tau_i) (X = Re z), from the
linear-noise theory of scripts/linear_noise_h2.py (OA linearization at z = 0
driven by the finite-N fluctuations, exact linear response for Lorentzian g):
    N<R^2> = Delta int dw/2pi ||G(iw)||_F^2,
    N<u^2> = Delta int dw/2pi |k(w)|^2 ||e1^T G(iw)||^2,
    G = (iw - A - B k(w) e1^T)^-1,   k(w) = a0 + sum a_i e^{-i w tau_i}.
The frequency integral is finite for unstable loops too, so stability is
enforced through the OA spectral abscissa (Chebyshev collocation).

Validated against long simulations (N = 2000, t in [1500, 2500) after
synchrony): theory 0.126 vs sim 0.127 for the trained network, 0.217 vs 0.241
for Pyragas k=1.5 tau=T0/2. Simulation windows at t ~ 200-400 are NOT
stationary (fluctuations still building up) and must not be used.

    python scripts/h2_opt.py --lams 0.03 0.1 0.3 1 --out runs/h2_opt.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desync import stability as st  # noqa: E402

W0, DELTA, K = 1.0, 0.05, 0.2
MU = K / 2 - DELTA
T0 = 2 * math.pi
# frequency grid: dense core + coarse tails (integrand ~ 1/w^2)
# (dw = 1e-3 resolves poles with |Re lambda| >= margin = 0.02; checked against 2e-4 to <0.1%)
_core = np.arange(-6.0, 6.0, 1e-3)
_tail = np.arange(6.0, 400.0, 5e-2)
W = np.concatenate([-_tail[::-1], _core, _tail])
DW = np.gradient(W)


def h2_cost(a0, a, taus):
    k = a0 + sum(ai * np.exp(-1j * W * ti) for ai, ti in zip(a, taus))
    # M = iw I - A - B k e1^T with A = [[mu, -w0], [w0, mu]], B = (1/2, 0)
    m00 = 1j * W - MU - 0.5 * k
    m01 = W0 * np.ones_like(W)
    m10 = -W0 * np.ones_like(W)
    m11 = 1j * W - MU
    det = m00 * m11 - m01 * m10
    g00, g01, g10, g11 = m11 / det, -m01 / det, -m10 / det, m00 / det
    fro = abs(g00) ** 2 + abs(g01) ** 2 + abs(g10) ** 2 + abs(g11) ** 2
    row = abs(g00) ** 2 + abs(g01) ** 2
    NR2 = DELTA * float((fro * DW).sum()) / (2 * math.pi)
    Nu2 = DELTA * float((abs(k) ** 2 * row * DW).sum()) / (2 * math.pi)
    return NR2, Nu2


def abscissa(a0, a, taus):
    A0, As, tt = st.oa_real_feedback(K, DELTA, W0, a0, list(a), list(taus))
    return float(st.spectral_abscissa(A0, As, tt, M=30))


def objective(lam, margin=0.02):
    def f(x, unpack):
        a0, a, taus = unpack(x)
        if any(t < 0.05 or t > 2 * T0 for t in taus):
            return 1e3
        ab = abscissa(a0, a, taus)
        if ab > -margin:
            return 1e3 + 100 * (ab + margin)
        R, u = h2_cost(a0, a, taus)
        return R + lam * u
    return f


def opt_pyragas(lam):
    f = objective(lam)
    unpack = lambda x: (-x[0], [x[0]], [x[1]])
    best = None
    grid = [np.array([k, tp * T0]) for k in np.linspace(0.1, 4, 25) for tp in np.linspace(0.05, 1.95, 39)]
    vals = [f(x, unpack) for x in grid]
    for i in np.argsort(vals)[:4]:
        x0 = grid[i]
        if True:
            r = minimize(f, x0, args=(unpack,), method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-7, maxiter=2000))
            if best is None or r.fun < best.fun:
                best = r
    a0, a, taus = unpack(best.x)
    return a0, a, taus


def opt_linear(lam, starts, m=4, seed=0):
    f = objective(lam)
    unpack = lambda x: (x[0], list(x[1:m + 1]), list(x[m + 1:]))
    rng = np.random.default_rng(seed)
    best = None
    inits = [np.r_[s[0], s[1], s[2]] for s in starts]
    for _ in range(2):
        inits.append(np.r_[rng.normal(-1, 0.5), rng.normal(0, 0.5, m), rng.uniform(0.1, 1.5, m) * T0])
    for x0 in inits:
        if f(x0, unpack) >= 1e3:
            continue
        r = minimize(f, x0, args=(unpack,), method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-7, maxiter=3000, adaptive=True))
        r = minimize(f, r.x, args=(unpack,), method="Powell", options=dict(maxiter=2000))
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--start", action="append", default=[],
                    help="JSON [a0, [a...], [taus...]] start for the 4-delay search (repeatable)")
    ap.add_argument("--out", default="runs/h2_opt.json")
    a = ap.parse_args()
    starts = [json.loads(s) for s in a.start]
    res = []
    for lam in a.lams:
        for kind in ["pyragas", "linear4"]:
            a0, av, tv = opt_pyragas(lam) if kind == "pyragas" else opt_linear(lam, starts)
            R, u = h2_cost(a0, av, tv)
            ab = abscissa(a0, av, tv)
            res.append(dict(lam=lam, kind=kind, a0=a0, a=list(map(float, av)), taus=list(map(float, tv)),
                            NR2=R, Nu2=u, J=R + lam * u, oa_abscissa=ab))
            print(f"lam={lam:<5g} {kind:8s} N<R2>={R:.4f} N<u2>={u:.4f} J={R + lam * u:.4f} "
                  f"abs={ab:+.3f} a0={a0:+.3f} a={np.round(av, 3).tolist()} "
                  f"tau/T0={np.round(np.array(tv) / T0, 3).tolist()}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
