r"""Spectra of linear delay-differential equations
        x'(t) = A0 x(t) + sum_i A_i x(t - tau_i),   x in R^d,
via Chebyshev collocation of the infinitesimal generator (Breda, Maset,
Vermiglio 2005), followed by Newton refinement on the characteristic
equation det Delta(lam) = 0,  Delta(lam) = lam I - A0 - sum_i A_i e^{-lam tau_i}.

Plus the Ott-Antonsen linearisation of the controlled incoherent state.
With z = x + i y, mu = K/2 - Delta, and a real feedback
U = a0 X(t) + sum_i a_i X(t - tau_i), X = Re z, entering as H_u = U e^{i beta}:
        z' = (mu + i w0) z + (e^{i beta}/2) U.
For beta = 0 the characteristic equation is
        (lam - mu)^2 + w0^2 - (lam - mu)/2 * (a0 + sum_i a_i e^{-lam tau_i}) = 0.
The nonlinear part of any feedback law does not enter: only the Jacobian of
the controller at X = 0 decides linear stability of R = 0.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- generic DDE
def cheb(M):
    """Trefethen's Chebyshev differentiation matrix on x_j = cos(j pi / M)."""
    if M == 0:
        return np.zeros((1, 1)), np.ones(1)
    x = np.cos(np.pi * np.arange(M + 1) / M)
    c = np.hstack([2, np.ones(M - 1), 2]) * (-1) ** np.arange(M + 1)
    X = np.tile(x, (M + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(M + 1))
    D -= np.diag(D.sum(1))
    return D, x


def _lagrange_row(nodes, theta):
    """Barycentric Lagrange basis (Chebyshev 2nd kind) evaluated at theta."""
    M = len(nodes) - 1
    w = (-1.0) ** np.arange(M + 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    d = theta - nodes
    hit = np.isclose(d, 0, atol=1e-14)
    if hit.any():
        row = np.zeros(M + 1)
        row[np.argmax(hit)] = 1.0
        return row
    t = w / d
    return t / t.sum()


def generator_matrix(A0, As, taus, M=40):
    A0 = np.atleast_2d(np.asarray(A0, float))
    d = A0.shape[0]
    taus = np.asarray(taus, float).ravel()
    tmax = taus.max() if len(taus) else 1.0
    D, x = cheb(M)
    nodes = 0.5 * tmax * (x - 1.0)  # theta_0 = 0, ..., theta_M = -tmax
    Dth = (2.0 / tmax) * D
    G = np.kron(Dth, np.eye(d))
    G[:d, :] = 0.0
    G[:d, :d] += A0
    for A, tau in zip(As, taus):
        row = _lagrange_row(nodes, -tau)
        G[:d, :] += np.kron(row[None, :], np.atleast_2d(A))
    return G


def char_matrix(lam, A0, As, taus):
    A0 = np.atleast_2d(np.asarray(A0, float))
    Dl = lam * np.eye(A0.shape[0]) - A0
    dDl = np.eye(A0.shape[0], dtype=complex)
    for A, tau in zip(As, taus):
        e = np.exp(-lam * tau)
        Dl = Dl - np.atleast_2d(A) * e
        dDl = dDl + tau * np.atleast_2d(A) * e
    return Dl, dDl


def newton_refine(lam, A0, As, taus, iters=30, tol=1e-12):
    for _ in range(iters):
        Dl, dDl = char_matrix(lam, A0, As, taus)
        try:
            step = 1.0 / np.trace(np.linalg.solve(Dl, dDl))
        except np.linalg.LinAlgError:
            break
        lam = lam - step
        if abs(step) < tol * max(1.0, abs(lam)):
            break
    return lam


def spectrum(A0, As, taus, M=40, n=8, refine=True):
    """Rightmost n characteristic roots (sorted by decreasing real part)."""
    if len(As) == 0 or np.max(np.abs(np.asarray(taus, float))) == 0:
        A = np.atleast_2d(np.asarray(A0, float)) + sum(np.atleast_2d(a) for a in As)
        ev = np.linalg.eigvals(A)
    else:
        ev = np.linalg.eigvals(generator_matrix(A0, As, taus, M))
    ev = ev[np.argsort(-ev.real)][: 3 * n]
    if refine and len(As):
        ev = np.array([newton_refine(l, A0, As, taus) for l in ev])
        ev = np.unique(np.round(ev, 9))
    ev = ev[np.argsort(-ev.real)]
    return ev[:n]


def spectral_abscissa(A0, As, taus, M=40):
    return float(spectrum(A0, As, taus, M=M, n=1)[0].real)


# ---------------------------------------------------------- Ott-Antonsen case
def oa_real_feedback(K, Delta, w0, a0, a, taus, beta=0.0):
    """Matrices for the OA-linearised incoherent state under real feedback
    U = a0 X(t) + sum_i a[i] X(t - taus[i]),  H_u = U e^{i beta}.
    State (x, y) = (Re z, Im z)."""
    mu = 0.5 * K - Delta
    cr, ci = 0.5 * np.cos(beta), 0.5 * np.sin(beta)
    A0 = np.array([[mu + cr * a0, -w0], [w0 + ci * a0, mu]])
    As = [np.array([[cr * ai, 0.0], [ci * ai, 0.0]]) for ai in np.atleast_1d(a)]
    return A0, As, np.atleast_1d(np.asarray(taus, float))


def oa_complex_feedback(K, Delta, w0, c0, c, taus):
    """Linear complex feedback S = c0 z(t) + sum_i c_i z(t - tau_i)
    (e.g. the linearisation of a controller acting on the analytic signal)."""
    mu = 0.5 * K - Delta
    R = lambda q: 0.5 * np.array([[q.real, -q.imag], [q.imag, q.real]])
    A0 = np.array([[mu, -w0], [w0, mu]]) + R(complex(c0))
    As = [R(complex(ci)) for ci in np.atleast_1d(c)]
    return A0, As, np.atleast_1d(np.asarray(taus, float))


def oa_pyragas(K, Delta, w0, gain, tau, beta=0.0):
    """u = gain [X(t - tau) - X(t)]."""
    return oa_real_feedback(K, Delta, w0, -gain, [gain], [tau], beta)


def oa_char_scalar(lam, K, Delta, w0, a0, a, taus):
    """Closed-form characteristic function (beta = 0) for checking."""
    mu = 0.5 * K - Delta
    E = a0 + sum(ai * np.exp(-lam * t) for ai, t in zip(np.atleast_1d(a), np.atleast_1d(taus)))
    return (lam - mu) ** 2 + w0 ** 2 - 0.5 * (lam - mu) * E


def stability_map(make_matrices, p1, p2, M=30):
    """Spectral abscissa over a grid; make_matrices(v1, v2) -> (A0, As, taus).
    Returns array (len(p1), len(p2)). (D-subdivision / stability chart.)"""
    out = np.empty((len(p1), len(p2)))
    for i, v1 in enumerate(p1):
        for j, v2 in enumerate(p2):
            out[i, j] = spectral_abscissa(*make_matrices(v1, v2), M=M)
    return out


# ----------------------------------------------------- learned controllers
def linearize_controller(ctrl, dtype=None):
    """Jacobian of a controller at the origin w.r.t. (X(t), X(t - tau_1..m)).
    Returns (a0, a (m,), taus (m,)) as numpy arrays."""
    import torch
    taus = ctrl.delays().detach()
    m = taus.shape[-1]
    dtype = dtype or taus.dtype
    x = torch.zeros(1, m + 1, dtype=dtype, device=taus.device, requires_grad=True)
    u = ctrl(x[:, 0], x[:, 1:], 0.0)
    (g,) = torch.autograd.grad(u.sum(), x)
    g = g[0].double().cpu().numpy()
    return g[0], g[1:], taus.double().cpu().numpy()


# ------------------------------------------------- PHT on the OA manifold
def oa_pht_rotating(K, Delta, w0, k, tau, guesses=None):
    r"""Exact OA rotating states z = R e^{i Omega t} under global PHT feedback
    S = k z^2 conj(z(t - tau)) (entering as H_u = S):
        (1 - R^2) (K + k R^2 cos(Omega tau)) = 2 Delta
        Omega = w0 + (k/2) R^2 (1 + R^2) sin(Omega tau).
    For large |k|:  R^2 ~ (K - 2 Delta) / (-k cos(Omega tau)),  i.e. R ~ |k|^{-1/2},
    smallest at Omega tau = pi (mod 2 pi) for k > 0 (tau = T/2) and Omega tau = 0
    for k < 0 (tau = T). PHT 2005 obtained the analogous result
    R^2 = C / (C - K cos(Omega tau)) from a phenomenological mean-field model
    (their Eq. 5-6); this is the exact Lorentzian/OA counterpart.
    Returns a list of distinct solutions (R, Omega) with 0 < R < 1."""
    from scipy.optimize import fsolve

    def f(v):
        R2, Om = v
        return [(1 - R2) * (K + k * R2 * np.cos(Om * tau)) - 2 * Delta,
                Om - w0 - 0.5 * k * R2 * (1 + R2) * np.sin(Om * tau)]

    guesses = guesses or [(r, w) for r in (0.02, 0.1, 0.3, 0.6)
                          for w in np.linspace(0.5 * w0, 1.5 * w0, 7)]
    sols = []
    for g in guesses:
        x, _, ier, _ = fsolve(f, g, full_output=True)
        if ier == 1 and 0 < x[0] < 1 and max(abs(np.asarray(f(x)))) < 1e-10:
            if not any(abs(x[0] - a ** 2) < 1e-7 and abs(x[1] - b) < 1e-7 for a, b in sols):
                sols.append((float(np.sqrt(x[0])), float(x[1])))
    return sorted(sols)
