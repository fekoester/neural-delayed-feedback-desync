"""Linear-noise (H2) estimate of the steady-state finite-N cost of a LINEAR
delayed mean-field feedback u = a0 X(t) + sum_i a_i X(t - tau_i), X = Re z.

Model (OA linearization at z = 0 plus finite-N drive; for a Lorentzian g this
equals the exact linear-response theory of the incoherent state):
    dz/dt = (i w0 - Delta + K/2) z + u/2 + eta,   <eta eta*> = (2 Delta / N) delta
so that without coupling/control N<|z|^2> = 1. With v = (Re z, Im z),
    N<R^2> = Delta * int dw/2pi ||G(iw)||_F^2,
    G(iw)  = (iw I - A - B k(w) e1^T)^-1,  k(w) = a0 + sum a_i e^{-i w tau_i}.

STATUS (Dec 2026): within ~20% of simulation for the trained neural
controller, but ~5x too high for Pyragas at tau = 1.5 T0; with quantile
frequencies the finite-N drive is not random-phase noise. Treat as an
estimate, not a bound.
"""
import numpy as np
w0, Delta, K = 1.0, 0.05, 0.2
mu = K/2 - Delta
A = np.array([[mu, -w0], [w0, mu]])
def cost(a0, a, taus, W=60.0, n=600001):
    w = np.linspace(-W, W, n)
    k = a0 + sum(ai*np.exp(-1j*w*ti) for ai, ti in zip(a, taus))
    # M(w) = i w I - A - B k e1^T,  B = (1/2, 0)
    M = np.zeros((n, 2, 2), complex)
    M[:, 0, 0] = 1j*w - A[0, 0] - 0.5*k; M[:, 0, 1] = -A[0, 1]
    M[:, 1, 0] = -A[1, 0];               M[:, 1, 1] = 1j*w - A[1, 1]
    G = np.linalg.inv(M)
    fro = (abs(G)**2).sum((1, 2))
    row = (abs(G[:, 0, :])**2).sum(1)
    dw = w[1]-w[0]
    NR2 = Delta*fro.sum()*dw/(2*np.pi)
    Nu2 = Delta*(abs(k)**2*row).sum()*dw/(2*np.pi)
    return NR2, Nu2
print("check K=0-like (a0=0, no ctrl, mu->-Delta):")
A0 = A.copy(); A[:] = [[-Delta, -w0], [w0, -Delta]]; print(cost(0, [], [])); A[:] = A0
# simulation values: N = 2000, same 64 states (runs/kur_n2000/compare.json)
runs = {
 "neural final": (-1.175, [-2.055, -0.3091, -0.1321, -0.02486], [0.6078, 2.83, 4.54, 6.543], 0.1047, 0.3354),
 "pyragas k=0.5 tau=1.5T0": (-0.5, [0.5], [9.42478], 0.1314, 0.0251),
 "pyragas k=1 tau=1.5T0": (-1.0, [1.0], [9.42478], 0.1244, 0.0957),
 "pyragas k=0.5 tau=0.5T0": (-0.5, [0.5], [3.14159], 0.1671, 0.0465),
 "pyragas k=1 tau=0.5T0": (-1.0, [1.0], [3.14159], 0.1122, 0.0905),
 "pyragas k=1.5 tau=0.5T0": (-1.5, [1.5], [3.14159], 0.0949, 0.1279),
 "pyragas k=2 tau=0.5T0": (-2.0, [2.0], [3.14159], 0.0978, 0.1846),
}
for name, (a0, a, t, sR, su) in runs.items():
    R, u = cost(a0, a, t)
    print(f"{name:26s} theory N<R2>={R:.4f} N<u2>={u:.4f} | sim N<R2>={sR:.4f} N<u2>={su:.4f}")
