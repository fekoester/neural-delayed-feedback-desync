"""LQG lower bound for steady-state mean-field control.

In steady state the controlled network equals its OA linearization driven by
finite-N noise (validated in scripts/h2_opt.py):
    dv = (A v + B u) dt + sqrt(Delta) dW,   v = (Re z, Im z),  (N-scaled)
    A = [[mu, -w0], [w0, mu]],  B = (cos b, sin b) / 2,  y = X = v_1 (exact).
Cost J = N<R^2> + lam N<u^2> = E[v^T v] + lam E[u^2].  Linear-Gaussian with
quadratic cost => separation: the optimum over ALL causal (incl. nonlinear,
neural, delayed) controllers seeing X(s<=t) is linear: Kalman filter + LQR.

Measurement is noiseless, so the filter is singular but reduced-order: v_1 is
known, v_2 is estimated from dv_1 = (a11 v1 + a12 v2 + b1 u) dt + dW_1, a 1-D
Kalman-Bucy filter with error variance s = Delta (a22 + sqrt(a22^2 + a12^2)) / a12^2.
    J_LQG = Delta tr(P) + s (B^T P e2)^2 / lam,   P: CARE(A, B, I, lam).
J_full = Delta tr(P) is the (unattainable) bound with the full state z observed.

The LQG compensator is first order:  u = k(s) X,
    k(s) = -(K1 + K2 L) - K2 n / (s - p + q K2),
which is evaluated on h2_opt's frequency grid as an independent check.

    python scripts/lqg_bound.py --out runs/lqg_bound.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_continuous_are

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2_opt as H  # noqa: E402

MU, W0, DELTA = H.MU, H.W0, H.DELTA
A = np.array([[MU, -W0], [W0, MU]])


def lqg(lam, beta):
    B = 0.5 * np.array([[math.cos(beta)], [math.sin(beta)]])
    P = solve_continuous_are(A, B, np.eye(2), np.array([[lam]]))
    Kc = (B.T @ P / lam).ravel()                       # u = -Kc v
    a11, a12, a21, a22 = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    s = DELTA * (a22 + math.sqrt(a22 ** 2 + a12 ** 2)) / a12 ** 2
    L = s * a12 / DELTA
    J_full = DELTA * float(np.trace(P))
    J_lqg = J_full + s * lam * Kc[1] ** 2
    # compensator X -> u
    b1, b2 = B.ravel()
    p, q, r = a22 - L * a12, b2 - L * b1, a21 - L * a11
    n = r + p * L - q * Kc[0] - q * Kc[1] * L
    d0, c, pole = -(Kc[0] + Kc[1] * L), -Kc[1] * n, p - q * Kc[1]
    return dict(J_full=J_full, J_lqg=J_lqg, s=s, L=L, Kc=Kc.tolist(),
                k_D=d0, k_c=c, k_pole=pole)


def h2_of_k(k, beta):
    """h2_opt.h2_cost for an arbitrary transfer function k(w) on the grid."""
    Wg = H.W
    cb, sb = math.cos(beta), math.sin(beta)
    m00 = 1j * Wg - MU - 0.5 * cb * k
    m01 = W0 * np.ones_like(Wg)
    m10 = -W0 - 0.5 * sb * k
    m11 = 1j * Wg - MU
    det = m00 * m11 - m01 * m10
    g00, g01, g10, g11 = m11 / det, -m01 / det, -m10 / det, m00 / det
    fro = abs(g00) ** 2 + abs(g01) ** 2 + abs(g10) ** 2 + abs(g11) ** 2
    row = abs(g00) ** 2 + abs(g01) ** 2
    NR2 = DELTA * float((fro * H.DW).sum()) / (2 * math.pi)
    Nu2 = DELTA * float((abs(k) ** 2 * row * H.DW).sum()) / (2 * math.pi)
    return NR2, Nu2


def closed_loop_eigs(r, beta):
    """3x3 closed loop (v1, v2, compensator state)."""
    B = 0.5 * np.array([math.cos(beta), math.sin(beta)])
    # compensator: xi' = pole xi + n_x X ; u = d0 X + c' xi  with c' n_x = c
    M = np.zeros((3, 3))
    M[:2, :2] = A + np.outer(B, [r["k_D"], 0.0])
    M[:2, 2] = B * r["k_c"]
    M[2, 0] = 1.0
    M[2, 2] = r["k_pole"]
    return np.linalg.eigvals(M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--n-beta", type=int, default=73, help="betas on [0, pi]")
    ap.add_argument("--check-betas", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75],
                    help="units of pi; grid cross-check of the compensator")
    ap.add_argument("--out", default="runs/lqg_bound.json")
    a = ap.parse_args()
    rows = []
    for lam in a.lams:
        for b in np.linspace(0, math.pi, a.n_beta):
            r = lqg(lam, float(b))
            rows.append(dict(lam=lam, beta=float(b), **r))
    checks = []
    for lam in a.lams:
        for bp in a.check_betas:
            b = bp * math.pi
            r = lqg(lam, b)
            k = r["k_D"] + r["k_c"] / (1j * H.W - r["k_pole"])
            NR2, Nu2 = h2_of_k(k, b)
            ev = closed_loop_eigs(r, b)
            checks.append(dict(lam=lam, beta=b, J_formula=r["J_lqg"], J_grid=NR2 + lam * Nu2,
                               NR2=NR2, Nu2=Nu2, max_re=float(ev.real.max()), **r))
            print(f"lam={lam:<5} beta={bp:.2f}pi  J_full={r['J_full']:.4f}  J_lqg={r['J_lqg']:.4f}"
                  f"  grid={NR2 + lam * Nu2:.4f} (NR2={NR2:.4f} Nu2={Nu2:.4f})  max Re={ev.real.max():+.3f}"
                  f"  k(s)={r['k_D']:+.3f}{r['k_c']:+.3f}/(s{-r['k_pole']:+.3f})")
    Path(a.out).write_text(json.dumps(dict(mu=MU, w0=W0, Delta=DELTA, rows=rows, checks=checks), indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
