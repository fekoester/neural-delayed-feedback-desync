r"""Delayed-feedback controllers.

Interface: a controller declares the delays it needs (`delays()`, shape (m,)
shared or (B, m) per batch element, or None) and maps
    (x_now (B,), x_del (B, m), t) -> u (B,)  [real]  or S (B,) [complex].
`x_now`/`x_del` are the measured mean field X (or, if `needs_complex`, the
privileged complex mean field Z = R e^{i Psi}).
`max_delay` bounds the delays (sizes the history buffer).

Sign convention: see systems.py. A real u enters as H_u = u e^{i beta}.
In the OA linearisation (beta = 0), with u = a0 X(t) + sum_i a_i X(t - tau_i):
    (lam - mu)^2 + w0^2 - (lam - mu)/2 * (a0 + sum_i a_i e^{-lam tau_i}) = 0,
mu = K/2 - Delta. (stability.py solves this in general.)
"""
from __future__ import annotations

import math

import numpy as np

import torch
from torch import nn


def _t(v, dtype=torch.float64):
    return torch.as_tensor(v, dtype=dtype)


class Controller(nn.Module):
    needs_complex = False
    max_delay = 0.0

    def delays(self):
        return None

    def reset(self, batch, generator=None):
        """Called at the start of each rollout (stateful controllers)."""


class Zero(Controller):
    def forward(self, x_now, x_del, t):
        return torch.zeros_like(x_now.real)


class Pyragas(Controller):
    """u = K [X(t - tau) - X(t)].  K, tau: scalars or per-batch (B,)."""

    def __init__(self, gain, tau, max_delay=None):
        super().__init__()
        self.register_buffer("gain", _t(gain))
        self.register_buffer("tau", _t(tau))
        self.max_delay = float(max_delay if max_delay is not None else self.tau.max())

    def delays(self):
        return self.tau.reshape(1) if self.tau.dim() == 0 else self.tau.reshape(-1, 1)

    def forward(self, x_now, x_del, t):
        return self.gain.to(x_now.dtype) * (x_del[:, 0] - x_now)


class LinearDelay(Controller):
    """u = a0 X(t) + sum_i a_i X(t - tau_i).
    Rosenblum-Pikovsky: a0 = 0, single delay, u = K X(t - tau).
    gains: (m+1,) or (B, m+1); taus: (m,) or (B, m)."""

    def __init__(self, gains, taus, max_delay=None, learnable=False):
        super().__init__()
        gains, taus = _t(gains), _t(taus)
        if learnable:
            self.gains, self.taus = nn.Parameter(gains), nn.Parameter(taus)
        else:
            self.register_buffer("gains", gains)
            self.register_buffer("taus", taus)
        self.max_delay = float(max_delay if max_delay is not None else taus.max())

    def delays(self):
        return self.taus

    def forward(self, x_now, x_del, t):
        g = self.gains.to(x_now.dtype)
        return g[..., 0] * x_now + (g[..., 1:] * x_del).sum(-1)


class PHT(Controller):
    r"""Popovych-Hauptmann-Tass nonlinear delayed feedback
        S(t) = k Z(t)^2 conj(Z(t - tau)).
    mode:
      'analytic'      : Z from the privileged complex mean field (needs_complex).
      'quarter_delay' : Z = X + iY reconstructed from the measured X alone,
                        Y(t) ~ X(t - T/4) (exact for X = R cos(w0 t + const)),
                        T = 2 pi / w0. Output complex S.
    real_part=True: apply Re S = k[x_tau (x^2 - y^2) + 2 x y y_tau] as a real
    stimulus (the form used for neuron models, e.g. BvdP / HR; Tass et al.).
    """

    def __init__(self, gain, tau, mode="analytic", omega0=None, max_delay=None,
                 real_part=False):
        super().__init__()
        if mode not in ("analytic", "quarter_delay"):
            raise ValueError(mode)
        self.mode, self.real_part = mode, real_part
        self.register_buffer("gain", _t(gain))
        self.register_buffer("tau", _t(tau))
        self.needs_complex = mode == "analytic"
        self.quarter = None
        if mode == "quarter_delay":
            if omega0 is None:
                raise ValueError("quarter_delay mode needs omega0")
            self.quarter = 0.5 * math.pi / omega0
        md = float(self.tau.max()) + (self.quarter or 0.0)
        self.max_delay = float(max_delay if max_delay is not None else md)

    def delays(self):
        tau = self.tau.reshape(1) if self.tau.dim() == 0 else self.tau.reshape(-1, 1)
        if self.mode == "quarter_delay":
            q = torch.full_like(tau, self.quarter)
            return torch.cat([q, tau, tau + q], -1)
        return tau

    def forward(self, x_now, x_del, t):
        k = self.gain.to(x_now.real.dtype)
        if self.mode == "analytic":
            S = k * x_now * x_now * x_del[:, 0].conj()
        else:
            Z = torch.complex(x_now, x_del[:, 0])
            Zd = torch.complex(x_del[:, 1], x_del[:, 2])
            S = k * Z * Z * Zd.conj()
        return S.real if self.real_part else S


class NeuralDelay(Controller):
    r"""u = u_max * tanh( [a.x + MLP(x) - MLP(0)] / u_max ),
    x = (X(t), X(t - tau_1), ..., X(t - tau_m)) * in_scale,
    tau_i = tau_min + (tau_max - tau_min) sigmoid(theta_i)  (learnable).

    * zero_at_origin: u(0) = 0 exactly (non-invasive at the incoherent state).
    * linear_skip: explicit linear part a, so the Jacobian at the origin
      (which alone decides linear stability of R = 0) is easy to read off:
      J = a + dMLP/dx(0).
    """

    def __init__(self, m=2, hidden=(64, 64), tau_init=None, tau_min=0.05,
                 tau_max=10.0, in_scale=1.0, u_max=None, zero_at_origin=True,
                 linear_skip=True, act=nn.SiLU, dtype=torch.float32):
        super().__init__()
        self.m, self.tau_min, self.tau_max = m, tau_min, tau_max
        self.max_delay = tau_max
        if tau_init is None:
            tau_init = torch.linspace(tau_min, tau_max, m + 2)[1:-1]
        p = (torch.as_tensor(tau_init, dtype=torch.float64) - tau_min) / (tau_max - tau_min)
        p = p.clamp(1e-4, 1 - 1e-4)
        self.theta = nn.Parameter(torch.log(p / (1 - p)).to(dtype))
        layers, d = [], m + 1
        for h in hidden:
            layers += [nn.Linear(d, h, dtype=dtype), act()]
            d = h
        layers += [nn.Linear(d, 1, dtype=dtype)]
        self.mlp = nn.Sequential(*layers)
        self.lin = nn.Parameter(torch.zeros(m + 1, dtype=dtype)) if linear_skip else None
        self.in_scale, self.u_max, self.zero_at_origin = in_scale, u_max, zero_at_origin

    def delays(self):
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.theta)

    @torch.no_grad()
    def init_linear(self, a0, a, taus=None, mlp_scale=1e-2):
        """Start from a given linear delayed feedback u = a0 X + sum a_i X(t - tau_i):
        set the delays (if given) and the linear skip, and shrink the MLP's output
        layer so the nonlinear part starts small but still receives gradients.
        E.g. Pyragas u = k [X(t - tau) - X(t)]: a0 = -k, a = (k, 0, ...)."""
        if self.lin is None:
            raise ValueError("init_linear needs linear_skip=True")
        if taus is not None:
            p = (torch.as_tensor(taus, dtype=torch.float64) - self.tau_min) / (self.tau_max - self.tau_min)
            p = p.clamp(1e-4, 1 - 1e-4)
            self.theta.copy_(torch.log(p / (1 - p)).to(self.theta))
        self.lin.copy_(torch.as_tensor([a0, *a], dtype=self.lin.dtype))
        self.mlp[-1].weight.mul_(mlp_scale)
        self.mlp[-1].bias.mul_(mlp_scale)

    def features(self, x_now, x_del):
        return torch.cat([x_now.unsqueeze(-1), x_del], -1) * self.in_scale

    def forward(self, x_now, x_del, t):
        dt_ = x_now.dtype
        xf = self.features(x_now, x_del).to(self.theta.dtype)
        u = self.mlp(xf)[..., 0]
        if self.zero_at_origin:
            u = u - self.mlp(torch.zeros(1, self.m + 1, dtype=xf.dtype, device=xf.device))[0, 0]
        if self.lin is not None:
            u = u + xf @ self.lin
        if self.u_max is not None:
            u = self.u_max * torch.tanh(u / self.u_max)
        return u.to(dt_)


class OUExcitation(Controller):
    """Open-loop Ornstein-Uhlenbeck excitation u (std sigma, correlation time
    tau_c), independent of the measurement: system-identification data."""

    def __init__(self, sigma, tau_c, dt):
        super().__init__()
        self.sigma, self.tau_c, self.dt = sigma, tau_c, dt
        self.u = None

    def reset(self, batch, generator=None, dtype=torch.float64, device="cpu"):
        self.gen = generator
        self.u = self.sigma * torch.randn(batch, generator=generator, dtype=dtype,
                                          device=device)

    def forward(self, x_now, x_del, t):
        if self.u is None or self.u.shape[0] != x_now.shape[0]:
            self.reset(x_now.shape[0], dtype=x_now.dtype, device=x_now.device)
        a = math.exp(-self.dt / self.tau_c)
        u = self.u
        self.u = a * u + self.sigma * math.sqrt(1 - a * a) * torch.randn(
            u.shape, generator=self.gen, dtype=u.dtype, device=u.device)
        return u


class AmplitudeSwitched(Controller):
    r"""Gain schedule between two delayed-feedback laws by the mean-field amplitude:
        A_hat = sqrt(X(t)^2 + X(t - T0/4)^2)       (exact amplitude for a sinusoid at w0),
        w     = sigmoid( ln(A_hat / theta) / width ),
        u     = clip( w u_big + (1 - w) u_small, +-u_max )   (u_big is already saturated:
                a hard clip keeps it unchanged where w ~ 1).
    `big` and `small` are delayed-feedback controllers with shared delays (m,); their
    delays and one quarter-period tap are concatenated."""

    def __init__(self, big, small, theta, width=0.5, quarter=math.pi / 2, u_max=2.0):
        super().__init__()
        self.big, self.small = big, small
        self.theta, self.width, self.u_max = float(theta), float(width), u_max
        self.register_buffer("quarter", _t([quarter]))
        self.mb = int(big.delays().numel())
        self.max_delay = max(big.max_delay, small.max_delay, quarter)

    def delays(self):
        db, ds_ = self.big.delays(), self.small.delays()
        q = self.quarter.to(db)
        return torch.cat([db.reshape(-1), ds_.reshape(-1).to(db), q])

    def weight(self, x_now, x_q):
        A = torch.sqrt(x_now ** 2 + x_q ** 2 + 1e-30)
        return torch.sigmoid(torch.log(A / self.theta) / self.width)

    def forward(self, x_now, x_del, t):
        mb = self.mb
        ub = self.big(x_now, x_del[:, :mb], t)
        us = self.small(x_now, x_del[:, mb:-1], t)
        w = self.weight(x_now, x_del[:, -1])
        u = w * ub + (1 - w) * us
        return u.clamp(-self.u_max, self.u_max) if self.u_max is not None else u


class DFScheduled(Controller):
    r"""Two-tap linear law with an amplitude-scheduled complex gain ("describing-function control"):
        X_q   = [X(t - d) - cos(w0 d) X] / sin(w0 d)   (quadrature, exact for a sinusoid at w0;
                d = T0/4 gives X(t - T0/4), a short d is less biased while R decays fast),
        A_hat = sqrt(X^2 + X_q^2),
        raw   = Re N(A_hat) X - Im N(A_hat) X_q          (transfer function N at w0 for a sinusoid),
        u     = u_max tanh(raw / u_max)   if saturate  else  clip(raw, +-u_max).
    N(a) is given on a log-amplitude grid (linear interpolation of Re N, Im N; held constant
    beyond the ends), e.g. a trained controller's measured describing function (which already
    contains its saturation: use saturate=False) or a theory schedule between k_LQG(i w0) and
    the full-state transient-optimal gain (saturate=True)."""

    def __init__(self, amps, N_re, N_im, quarter=math.pi / 2, u_max=2.0, saturate=False, w0=1.0):
        super().__init__()
        self.register_buffer("loga", torch.log(_t(amps)))
        self.register_buffer("Nre", _t(N_re))
        self.register_buffer("Nim", _t(N_im))
        self.register_buffer("quarter", _t([quarter]))
        self.u_max, self.saturate = u_max, saturate
        self.cq, self.sq = math.cos(w0 * quarter), math.sin(w0 * quarter)
        self.max_delay = quarter

    def delays(self):
        return self.quarter

    def _interp(self, la, y):
        g = self.loga.to(la)
        la = la.clamp(g[0], g[-1])
        i = torch.searchsorted(g, la.contiguous()).clamp(1, len(g) - 1)
        w = (la - g[i - 1]) / (g[i] - g[i - 1])
        y = y.to(la)
        return y[i - 1] + w * (y[i] - y[i - 1])

    def forward(self, x_now, x_del, t):
        xq = (x_del[:, 0] - self.cq * x_now) / self.sq
        la = 0.5 * torch.log(x_now ** 2 + xq ** 2 + 1e-30)
        raw = self._interp(la, self.Nre) * x_now - self._interp(la, self.Nim) * xq
        if self.u_max is None:
            return raw
        return self.u_max * torch.tanh(raw / self.u_max) if self.saturate else raw.clamp(-self.u_max, self.u_max)


class _LinearTaps(nn.Module):
    """a0 X + sum_i a_i X(t - tau_i), tau_i = tau_min + (tau_max - tau_min) sigmoid(theta_i)."""

    def __init__(self, a0, a, taus, tau_min, tau_max, dtype=torch.float64):
        super().__init__()
        self.tau_min, self.tau_max = tau_min, tau_max
        p = ((torch.as_tensor(taus, dtype=torch.float64) - tau_min) / (tau_max - tau_min)).clamp(1e-4, 1 - 1e-4)
        self.theta = nn.Parameter(torch.log(p / (1 - p)).to(dtype))
        self.lin = nn.Parameter(torch.as_tensor([a0, *a], dtype=dtype))

    def delays(self):
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.theta)

    def forward(self, x_now, x_del):
        return torch.cat([x_now.unsqueeze(-1), x_del], -1).to(self.lin) @ self.lin


class BlendedLinear(Controller):
    r"""Two delayed linear laws blended by the mean-field amplitude (a learnable gain schedule):
        X_q   = [X(t - d) - cos(w0 d) X] / sin(w0 d),     A_hat = sqrt(X^2 + X_q^2),
        w     = sigmoid( (ln A_hat - ln theta) / s ),
        u     = u_max tanh( [w L_big + (1 - w) L_small] / u_max ),
        L     = a0 X + sum_i a_i X(t - tau_i)   (4 delays each).
    Learnable: both gain vectors and delay sets, ln theta, ln s, and d in (d_min, d_max).
    Delay-type parameters (the tau logits and d's logit) are exposed by `delay_parameters()`."""

    def __init__(self, big, small, theta=0.1, s=0.5, d=0.4, d_min=0.1, d_max=math.pi / 2,
                 tau_min=0.04, tau_max=4 * math.pi, u_max=2.0, w0=1.0, dtype=torch.float64):
        super().__init__()
        self.big = _LinearTaps(*big, tau_min, tau_max, dtype)
        self.small = _LinearTaps(*small, tau_min, tau_max, dtype)
        self.log_theta = nn.Parameter(torch.tensor(math.log(theta), dtype=dtype))
        self.log_s = nn.Parameter(torch.tensor(math.log(s), dtype=dtype))
        p = (d - d_min) / (d_max - d_min)
        self.d_logit = nn.Parameter(torch.tensor(math.log(p / (1 - p)), dtype=dtype))
        self.d_min, self.d_max, self.u_max, self.w0 = d_min, d_max, u_max, w0
        self.m_big = len(big[1])
        self.max_delay = tau_max

    def d(self):
        return self.d_min + (self.d_max - self.d_min) * torch.sigmoid(self.d_logit)

    def delays(self):
        return torch.cat([self.big.delays(), self.small.delays(), self.d().reshape(1)])

    def delay_parameters(self):
        return [self.big.theta, self.small.theta, self.d_logit]

    def weight(self, x_now, x_d):
        wd = self.w0 * self.d()
        xq = (x_d - torch.cos(wd) * x_now) / torch.sin(wd)
        la = 0.5 * torch.log(x_now ** 2 + xq ** 2 + 1e-30)
        return torch.sigmoid((la - self.log_theta) / torch.exp(self.log_s))

    def forward(self, x_now, x_del, t):
        mb = self.m_big
        xd = x_del.to(self.log_theta)
        xn = x_now.to(self.log_theta)
        w = self.weight(xn, xd[:, -1])
        raw = w * self.big(xn, xd[:, :mb]) + (1 - w) * self.small(xn, xd[:, mb:-1])
        u = self.u_max * torch.tanh(raw / self.u_max) if self.u_max is not None else raw
        return u.to(x_now.dtype)

    def describe(self):
        with torch.no_grad():
            return dict(big=dict(a0=self.big.lin[0].item(), a=self.big.lin[1:].tolist(), taus=self.big.delays().tolist()),
                        small=dict(a0=self.small.lin[0].item(), a=self.small.lin[1:].tolist(), taus=self.small.delays().tolist()),
                        theta=math.exp(self.log_theta.item()), s=math.exp(self.log_s.item()), d=self.d().item())


class AdaptiveGRU(Controller):
    r"""Adaptive delayed feedback: a GRU sets the gains of a linear delayed law online.
        f   = (X(t), X(t - tau_1), ..., X(t - tau_m))          (tau learnable),
        h   <- GRU( [tanh(c f), u(t - dt) / u_max, ln(|f|^2/(m+1) + 1e-6) / 5],  h )   every `every` steps,
        g   = gain_scale * W h + b,
        u   = u_max tanh( g . f / u_max ).
    u is linear in the measured signal for a given internal state (u = 0 at X = 0), and the state
    sees the controller's own past output (efference copy): enough to identify the actuation
    phase beta from the closed-loop response and to schedule the gains on amplitude."""

    def __init__(self, m=4, hidden=32, tau_init=None, tau_min=0.04, tau_max=4 * math.pi, u_max=2.0,
                 every=5, in_scale=5.0, gain_scale=5.0, dtype=torch.float64):
        super().__init__()
        self.m, self.tau_min, self.tau_max, self.max_delay = m, tau_min, tau_max, tau_max
        if tau_init is None:
            tau_init = torch.linspace(tau_min, tau_max, m + 2)[1:-1]
        p = ((torch.as_tensor(tau_init, dtype=torch.float64) - tau_min) / (tau_max - tau_min)).clamp(1e-4, 1 - 1e-4)
        self.theta = nn.Parameter(torch.log(p / (1 - p)).to(dtype))
        self.cell = nn.GRUCell(m + 3, hidden, dtype=dtype)
        self.head = nn.Linear(hidden, m + 1, dtype=dtype)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.zero_()
        self.hidden, self.u_max, self.every = hidden, u_max, every
        self.in_scale, self.gain_scale = in_scale, gain_scale
        self.h = None

    def delays(self):
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.theta)

    def reset(self, batch, generator=None, dtype=None, device="cpu"):
        dtype = dtype or self.theta.dtype
        self.h = torch.zeros(batch, self.hidden, dtype=self.theta.dtype, device=device)
        self.u_prev = torch.zeros(batch, dtype=self.theta.dtype, device=device)
        self.k, self.g = 0, None

    def forward(self, x_now, x_del, t):
        f = torch.cat([x_now.unsqueeze(-1), x_del], -1).to(self.theta)
        if self.h is None or self.h.shape[0] != f.shape[0]:
            self.reset(f.shape[0], device=f.device)
        if self.k % self.every == 0 or self.g is None:
            la = torch.log((f * f).mean(-1, keepdim=True) + 1e-6) / 5
            inp = torch.cat([torch.tanh(self.in_scale * f), (self.u_prev / self.u_max).unsqueeze(-1), la], -1)
            self.h = self.cell(inp, self.h)
            self.g = self.gain_scale * self.head(self.h)
        self.k += 1
        u = self.u_max * torch.tanh((self.g * f).sum(-1) / self.u_max)
        self.u_prev = u
        return u.to(x_now.dtype)


class CertaintyEquivalence(Controller):
    r"""Designed adaptive baseline for unknown actuation phase beta: a Bayesian bank of
    extended Kalman filters (multiple-model adaptive estimation) + certainty-equivalence control.

    Model m has a fixed beta_m = 2 pi m / M (or the given `betas`) and runs an EKF on v = (Re z, Im z)
    with the exact OA drift
        dz/dt = (-Delta + i w0 + K/2) z - (K/2)|z|^2 z + (1/2)(u e^{i beta_m} - u e^{-i beta_m} z^2) + noise,
    process noise Delta/N per component and unit time (x q_mult), measurement X = Re z (variance r_meas).
    Model weights follow Bayes' rule on the innovations e_m with variance S_m,
        log w_m += -(e_m^2 / S_m + log S_m) / 2,
    with a hazard rate (w <- (1 - h) w + h / M per step) so that a jump of beta is re-identified.

    Control uses the maximum-a-posteriori model: w = z_hat e^{-i beta_hat} is the state in the beta = 0
    frame, and u = -u_max tanh(k(|z_hat|) . (Re w, Im w) / u_max), where k blends from the LQR gain
    (small |z|, exactly LQG at the floor when beta is right) to the best saturated full-state transient
    law (large |z|) through sigma((ln|z_hat| - ln r_sw) / s_sw).

    The filter is initialized from the measurement and the quarter-period tap: for the (uncontrolled,
    synchronized) history Im z(t) = X(t - pi/(2 w0)).
    """

    def __init__(self, M=32, betas=None, dt=0.02, w0=1.0, Delta=0.05, K=0.2, N=2000, k_tr=(5.217, 3.820),
                 k_lqr=(4.324, 1.959), r_sw=0.1, s_sw=0.3, u_max=2.0, q_mult=10.0, r_meas=1e-8, hazard=1e-3,
                 P_y0=1e-2, w0_grid=None, lam=0.1):
        super().__init__()
        b = torch.as_tensor(betas if betas is not None else 2 * math.pi * torch.arange(M) / M, dtype=torch.float64)
        b = b.reshape(-1) if b.dim() <= 1 else b  # (M,) or (B, M)
        self.dt, self.w0, self.Delta, self.K, self.N = dt, w0, Delta, K, N
        self.k_tr, self.k_lqr = torch.tensor(k_tr, dtype=torch.float64), torch.tensor(k_lqr, dtype=torch.float64)
        if w0_grid is not None:
            # joint (beta, w0) bank: every beta hypothesis paired with every w0 hypothesis; the small-amplitude
            # gain of each model is the LQR gain of its own linearization (mu = K/2 - Delta, w0_m)
            from scipy.linalg import solve_continuous_are
            wg = torch.as_tensor(w0_grid, dtype=torch.float64).reshape(-1)
            Mb, Mw = b.shape[-1], len(wg)
            b = b.repeat_interleave(Mw, dim=-1)
            self.register_buffer("w0m", wg.repeat(Mb))
            mu, Bm = K / 2 - Delta, 0.5 * np.array([[1.0], [0.0]])
            kl = [(Bm.T @ solve_continuous_are(np.array([[mu, -w], [w, mu]]), Bm, np.eye(2), np.array([[lam]]))
                   / lam).ravel() for w in wg.tolist()]
            self.register_buffer("klq_m", torch.tensor(np.array(kl)).repeat(Mb, 1))  # (M, 2)
        else:
            self.w0m, self.klq_m = None, None
        self.register_buffer("betas", b)
        self.r_sw, self.s_sw, self.u_max = r_sw, s_sw, u_max
        self.q = q_mult * Delta / N
        self.r_meas, self.hazard, self.P_y0 = r_meas, hazard, P_y0
        self.quarter = math.pi / (2 * w0)
        self.max_delay = self.quarter
        self.z = None

    def delays(self):
        return torch.tensor([self.quarter], dtype=torch.float64)

    def reset(self, batch, generator=None, dtype=None, device="cpu"):
        self.z, self.t_prev = None, None
        self.trace = []

    def _beta(self, B):
        return self.betas.expand(B, -1) if self.betas.dim() == 1 else self.betas

    def _a(self, dev):
        if self.w0m is None:
            return complex(-self.Delta + self.K / 2, self.w0)
        return torch.complex(torch.full_like(self.w0m, -self.Delta + self.K / 2), self.w0m).to(dev)

    def _drift(self, z, u, eib):
        a = self._a(z.device)
        return a * z - (self.K / 2) * (z * z.conj()) * z + 0.5 * u * (eib - eib.conj() * z * z)

    def forward(self, x_now, x_del, t):
        X = x_now.real.to(torch.float64)
        B = X.shape[0]
        beta = self._beta(B).to(X.device)
        M = beta.shape[1]
        eib = torch.polar(torch.ones_like(beta), beta)
        if self.z is None:  # initialize every model at the same state
            y0 = x_del[:, 0].real.to(torch.float64)
            self.z = torch.complex(X, y0).unsqueeze(1).expand(B, M).clone()
            self.Pxx = torch.full((B, M), self.r_meas, dtype=torch.float64, device=X.device)
            self.Pxy = torch.zeros(B, M, dtype=torch.float64, device=X.device)
            self.Pyy = torch.full((B, M), self.P_y0, dtype=torch.float64, device=X.device)
            self.logw = torch.full((B, M), -math.log(M), dtype=torch.float64, device=X.device)
        else:
            if abs((t - self.t_prev) - self.dt) > 1e-6:
                raise ValueError(f"CertaintyEquivalence built for dt = {self.dt}, got {t - self.t_prev}")
            dt, z, u = self.dt, self.z, self.u_prev.unsqueeze(1)
            # mean: Heun step of the OA drift; covariance: Phi P Phi^T + q dt I with Phi = I + dt J(z)
            f0 = self._drift(z, u, eib)
            z1 = z + dt * f0
            zn = z + 0.5 * dt * (f0 + self._drift(z1, u, eib))
            A1 = self._a(z.device) - self.K * (z * z.conj()) - u * eib.conj() * z
            A2 = -(self.K / 2) * z * z
            Jxx, Jxy = (A1 + A2).real, -(A1 - A2).imag
            Jyx, Jyy = (A1 + A2).imag, (A1 - A2).real
            a11, a12, a21, a22 = 1 + dt * Jxx, dt * Jxy, dt * Jyx, 1 + dt * Jyy
            Pxx, Pxy, Pyy = self.Pxx, self.Pxy, self.Pyy
            # P' = Phi P Phi^T
            t11 = a11 * Pxx + a12 * Pxy
            t12 = a11 * Pxy + a12 * Pyy
            t21 = a21 * Pxx + a22 * Pxy
            t22 = a21 * Pxy + a22 * Pyy
            self.Pxx = t11 * a11 + t12 * a12 + self.q * dt
            self.Pxy = t11 * a21 + t12 * a22
            self.Pyy = t21 * a21 + t22 * a22 + self.q * dt
            self.z = zn
        # measurement update with X
        e = X.unsqueeze(1) - self.z.real
        S = self.Pxx + self.r_meas
        Kx, Ky = self.Pxx / S, self.Pxy / S
        self.z = self.z + torch.complex(Kx * e, Ky * e)
        Pxx, Pxy, Pyy = self.Pxx, self.Pxy, self.Pyy
        self.Pxx, self.Pxy, self.Pyy = Pxx - Kx * Pxx, Pxy - Kx * Pxy, Pyy - Ky * Pxy
        lw = self.logw - 0.5 * (e * e / S + torch.log(S))
        w = torch.softmax(lw, dim=1)
        w = (1 - self.hazard) * w + self.hazard / M
        self.logw = torch.log(w)
        # certainty-equivalence control on the MAP model
        m = self.logw.argmax(1, keepdim=True)
        zh = self.z.gather(1, m)[:, 0]
        bh = beta.gather(1, m)[:, 0]
        wz = zh * torch.polar(torch.ones_like(bh), -bh)
        r = zh.abs().clamp_min(1e-12)
        s = torch.sigmoid((torch.log(r) - math.log(self.r_sw)) / self.s_sw).unsqueeze(1)
        k_small = self.k_lqr.to(X.device) if self.klq_m is None else self.klq_m.to(X.device)[m[:, 0]]
        k = s * self.k_tr.to(X.device) + (1 - s) * k_small
        ul = -(k[:, 0] * wz.real + k[:, 1] * wz.imag)
        u = self.u_max * torch.tanh(ul / self.u_max)
        self.u_prev, self.t_prev = u, t
        self.beta_hat, self.w_map = bh, w.gather(1, m)[:, 0]
        if self.w0m is not None:
            self.w0_hat = self.w0m.to(X.device)[m[:, 0]]
        return u.to(x_now.dtype)

