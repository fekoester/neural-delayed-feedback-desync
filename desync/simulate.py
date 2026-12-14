r"""Fixed-step closed-loop simulator with delayed feedback.

Each step n (t = n dt):
  1. measure X_n = observe(x_n) (+ optional measurement noise) and push it
     into the delay line (so the newest history sample is at time t);
  2. u_n = controller(X_n, X(t - tau_1..m), t)    [zero-order hold over the step];
  3. stochastic Heun step (additive noise; Heun = Stratonovich = Ito here):
        x~ = x + dt f(x,u) + dW,  x' = x + dt/2 [f(x,u) + f(x~,u)] + dW.
Loss terms (time averages after t_skip): <R^2>, <|u|^2>, <(X - <X>)^2>-like
<X^2>. Differentiable end-to-end in `differentiable=True` mode, including
w.r.t. the delays (Catmull-Rom history interpolation, see delay.py).

Truncated BPTT: pass tbptt=k and a segment_callback(seg_terms); every k steps
the callback receives the segment's (differentiable) share of the loss terms
(normalised so the segment shares sum to the full time averages), e.g. to call
.backward(); then state and history are detached.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .delay import DelayLine
from .controllers import Zero


@dataclass
class Rollout:
    t: torch.Tensor
    X: torch.Tensor  # (B, n_rec)
    R: torch.Tensor
    u: torch.Tensor  # control signal (real, or complex S)
    terms: dict = field(default_factory=dict)  # R2, u2, X2: (B,)


class Simulator:
    def __init__(self, system, controller=None, dt=0.01, max_delay=None,
                 differentiable=False, obs_noise=0.0, generator=None):
        self.sys = system
        self.ctrl = controller if controller is not None else Zero()
        self.dt = float(dt)
        md = max(max_delay or 0.0, getattr(self.ctrl, "max_delay", 0.0), 2 * self.dt)
        self.differentiable = differentiable
        self.obs_noise = obs_noise
        self.gen = generator
        real = torch.empty(0, dtype=system.dtype).real.dtype
        self.real_dtype = real
        kw = dict(dtype=real, device=system.device, differentiable=differentiable)
        self.hist = DelayLine(self.dt, md, system.B, **kw)
        self.hist_c = None
        if getattr(self.ctrl, "needs_complex", False):
            ckw = dict(kw, dtype=torch.complex128 if real == torch.float64 else torch.complex64)
            self.hist_c = DelayLine(self.dt, md, system.B, **ckw)
        self.t = 0.0

    # --------------------------------------------------------------- helpers
    def _noise(self, x):
        sc = self.sys.noise_scale(self.dt)
        if sc is None:
            return None
        if torch.is_complex(x):
            re = torch.randn(x.shape, generator=self.gen, dtype=self.real_dtype, device=x.device)
            im = torch.randn(x.shape, generator=self.gen, dtype=self.real_dtype, device=x.device)
            return sc * torch.complex(re, im)
        return sc * torch.randn(x.shape, generator=self.gen, dtype=x.dtype, device=x.device)

    def step(self, x, u):
        f1 = self.sys.drift(x, u)
        dW = self._noise(x)
        xp = x + self.dt * f1
        if dW is not None:
            xp = xp + dW
        f2 = self.sys.drift(xp, u)
        xn = x + 0.5 * self.dt * (f1 + f2)
        if dW is not None:
            xn = xn + dW
        return self.sys.postprocess(xn)

    def _measure(self, x):
        X = self.sys.observe(x)
        if self.obs_noise:
            X = X + self.obs_noise * torch.randn(X.shape, generator=self.gen,
                                                 dtype=X.dtype, device=X.device)
        return X

    def _push(self, x):
        X = self._measure(x)
        self.hist.push(X)
        Z = None
        if self.hist_c is not None:
            Z = self.sys.mean_field(x)
            self.hist_c.push(Z)
        return X, Z

    # ---------------------------------------------------------------- public
    @torch.no_grad()
    def warmup(self, x, T, record_every=0):
        """Uncontrolled evolution for time T (>= history length); fills the
        delay lines. Returns final state (and recorded X, R if requested)."""
        n = max(int(round(T / self.dt)), self.hist.L)
        Xs, Rs = [], []
        for i in range(n):
            X, _ = self._push(x)
            if record_every and i % record_every == 0:
                Xs.append(X.clone()); Rs.append(self.sys.order_parameter(x))
            x = self.step(x, None)
            self.t += self.dt
        if record_every:
            return x, torch.stack(Xs, 1), torch.stack(Rs, 1)
        return x

    def load_history(self, X_hist, Z_hist=None):
        """Load a stored measurement history (B, n), oldest first."""
        self.hist.fill(X_hist)
        if self.hist_c is not None:
            if Z_hist is None:
                raise ValueError("controller needs complex history")
            self.hist_c.fill(Z_hist)

    def run(self, x, T, *, record_every=1, t_skip=0.0, tbptt=None,
            segment_callback=None, record=True):
        n = int(round(T / self.dt))
        n_skip = int(round(t_skip / self.dt))
        n_avg = max(n - n_skip, 1)
        reset = getattr(self.ctrl, "reset", None)
        if reset is not None and not isinstance(self.ctrl, Zero):
            try:
                reset(self.sys.B, generator=self.gen, dtype=self.real_dtype,
                      device=self.sys.device)
            except TypeError:
                reset(self.sys.B, generator=self.gen)
        tau = self.ctrl.delays()
        line = self.hist_c if self.ctrl.needs_complex else self.hist
        prep = line.prepare(tau) if tau is not None else None
        zero = torch.zeros(self.sys.B, dtype=self.real_dtype, device=self.sys.device)
        acc = {k: zero.clone() for k in ("R2", "u2", "X2")}
        seg = {k: zero.clone() for k in ("R2", "u2", "X2")}
        ts, Xs, Rs, us = [], [], [], []
        for i in range(n):
            X, Z = self._push(x)
            xin = Z if self.ctrl.needs_complex else X
            xdel = line.read(prep) if prep is not None else xin[:, None][:, :0]
            u = self.ctrl(xin, xdel, self.t)
            R = self.sys.order_parameter(x)
            u2 = (u * u.conj()).real if torch.is_complex(u) else u * u
            if i >= n_skip:
                seg["R2"] = seg["R2"] + R * R / n_avg
                seg["u2"] = seg["u2"] + u2 / n_avg
                seg["X2"] = seg["X2"] + X * X / n_avg
            if record and i % record_every == 0:
                ts.append(self.t); Xs.append(X.detach()); Rs.append(R.detach())
                us.append(u.detach())
            x = self.step(x, u)
            self.t += self.dt
            if tbptt and (i + 1) % tbptt == 0 and i + 1 < n:
                x, seg, acc = self._segment_end(x, seg, acc, segment_callback)
                if tau is not None:  # fresh graph tau -> interpolation weights
                    tau = self.ctrl.delays()
                    prep = line.prepare(tau)
        if segment_callback is not None:
            x, seg, acc = self._segment_end(x, seg, acc, segment_callback)
        else:
            acc = {k: acc[k] + seg[k] for k in acc}
        out = Rollout(
            t=torch.tensor(ts, dtype=self.real_dtype),
            X=torch.stack(Xs, 1) if Xs else None,
            R=torch.stack(Rs, 1) if Rs else None,
            u=torch.stack(us, 1) if us else None,
            terms=acc,
        )
        return x, out

    def _segment_end(self, x, seg, acc, cb):
        if cb is not None:
            cb(seg)
            seg = {k: v.detach() for k, v in seg.items()}
        acc = {k: acc[k] + seg[k] for k in acc}
        seg = {k: torch.zeros_like(v) for k, v in seg.items()}
        x = x.detach()
        self.hist.detach_()
        if self.hist_c is not None:
            self.hist_c.detach_()
        if cb is None:
            acc = {k: v.detach() for k, v in acc.items()}
        return x, seg, acc
