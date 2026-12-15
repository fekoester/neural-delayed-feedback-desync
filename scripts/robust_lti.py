r"""Can one LTI delayed-feedback law stabilize the incoherent state for an unknown beta?

Closed loop of the OA linearization with u = a0 X + sum_i a_i X(t - tau_i) and actuation phase beta:
    (lam - mu)^2 + w0^2 - (1/2) k(lam) [cos(beta) (lam - mu) - w0 sin(beta)] = 0,
    k(lam) = a0 + sum_i a_i e^{-lam tau_i}.
G_{beta + pi} = -G_beta, so the full circle contains the sign-flipped plant.

For intervals beta in [c - W/2, c + W/2] (c also optimized) minimize the worst-case spectral
abscissa  max_beta alpha(k, beta)  over 4-delay laws (Nelder-Mead, many restarts, warm starts
from the H2 optima). alpha* < 0: a robust stabilizer exists; alpha* > 0: none found (the
incoherent state is unstable for some beta in the interval under every law tried).
For feasible widths also the robust H2 cost  mean_beta J(k, beta)  (lam = 0.1) is minimized.

    python scripts/robust_lti.py --out runs/robust_lti.json
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2_opt as H  # noqa: E402
import lqg_bound as LQ  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--widths", type=float, nargs="*", default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
                help="interval widths in units of pi")
ap.add_argument("--nb", type=int, default=25, help="beta grid points per interval")
ap.add_argument("--restarts", type=int, default=48)
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--procs", type=int, default=8)
ap.add_argument("--out", required=True)
a = ap.parse_args()
T0 = 2 * math.pi
H2 = json.loads((Path(__file__).resolve().parents[1] / "runs" / "h2_beta.json").read_text())
WARM = [r for r in H2 if r["kind"] == "linear4" and r.get("feasible", True) and abs(r["lam"] - a.lam) < 1e-9]


def unpack(x):
    return x[0], list(x[1:5]), list(np.clip(x[5:9], 0.05, 2 * T0))


def worst_abscissa(x, betas):
    a0, av, tv = unpack(x)
    return max(H.abscissa(a0, av, tv, b) for b in betas)


def solve_width(W):
    t0 = time.time()
    rng = np.random.default_rng(int(1000 * W))
    best = (np.inf, None, None)
    centers = np.linspace(0, 2, 8, endpoint=False) if W < 2 else [0.0]
    starts = []
    for r in WARM:  # H2 optima, centred on their own beta
        starts.append((r["beta"] / math.pi, np.r_[r["a0"], r["a"], r["taus"]]))
    for _ in range(a.restarts):
        starts.append((rng.choice(centers), np.r_[rng.normal(0, 4), rng.normal(0, 3, 4), rng.uniform(0.1, T0, 4)]))
    for c, x0 in starts:
        betas = math.pi * (c + W * (np.linspace(-0.5, 0.5, a.nb) if W < 2 else np.linspace(0, 1, a.nb, endpoint=False)))
        res = minimize(worst_abscissa, x0, args=(betas,), method="Nelder-Mead",
                       options=dict(maxiter=1500, xatol=1e-4, fatol=1e-5))
        if res.fun < best[0]:
            best = (float(res.fun), res.x.tolist(), float(c))
    out = dict(width=W, alpha_star=best[0], x=best[1], center=best[2], t=time.time() - t0)
    # profile of the best law over the interval, and robust H2 if feasible
    c = best[2]
    betas = math.pi * (c + W * (np.linspace(-0.5, 0.5, 49) if W < 2 else np.linspace(0, 1, 49, endpoint=False)))
    a0, av, tv = unpack(np.array(best[1]))
    out["profile"] = [[float(b), H.abscissa(a0, av, tv, b)] for b in betas]
    if best[0] < -0.01:
        bg = betas[::4]

        def rob(x):
            a0, av, tv = unpack(x)
            J = 0.0
            for b in bg:
                if H.abscissa(a0, av, tv, b) > -0.01:
                    return 1e3
                R, u = H.h2_cost(a0, av, tv, b)
                J += (R + a.lam * u) / len(bg)
            return J
        res = minimize(rob, np.array(best[1]), method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-4, fatol=1e-5))
        a0, av, tv = unpack(res.x)
        per = []
        for b in bg:
            R, u = H.h2_cost(a0, av, tv, b)
            per.append([float(b), R + a.lam * u, LQ.lqg(a.lam, float(b))["J_lqg"]])
        out["robust_h2"] = dict(J_mean=float(res.fun), x=res.x.tolist(), per_beta=per)
    print(f"W = {W} pi: alpha* = {best[0]:+.4f} (center {c} pi) "
          f"{'robust J = %.4f' % out['robust_h2']['J_mean'] if 'robust_h2' in out else ''} [{out['t']:.0f}s]",
          flush=True)
    return out


if __name__ == "__main__":
    with Pool(min(a.procs, len(a.widths))) as p:
        res = p.map(solve_width, a.widths)
    Path(a.out).write_text(json.dumps(dict(lam=a.lam, nb=a.nb, restarts=a.restarts, results=res)))
    print("wrote", a.out)
