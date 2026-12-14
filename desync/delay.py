r"""History buffer for a scalar (per batch element) observable on a uniform
time grid, with differentiable fractional-delay readout.

Readout of x(t - tau), t = time of the newest sample, uses Catmull-Rom cubic
interpolation between lags k = floor(tau/dt) and k+1 (s = tau/dt - k):

    x(t - tau) ~ w_{-1}(s) x_{k-1} + w_0(s) x_k + w_1(s) x_{k+1} + w_2(s) x_{k+2}

x_j = sample j steps in the past. The interpolant is C^1 in tau, so
d x(t - tau)/d tau is continuous (linear interpolation would make it jump at
grid points); it is O(dt^3) accurate for smooth signals. Gradients w.r.t. tau
flow through the weights w(s); gradients w.r.t. the samples flow through the
stored tensors (differentiable mode only).

Two storage modes:
  * differentiable=True : deque of tensors (autograd-safe, no in-place ops).
  * differentiable=False: preallocated ring tensor with in-place writes (fast,
    for data generation and parameter sweeps under torch.no_grad()).

Delays may be shared, shape (m,), or per batch element, shape (B, m).
Requires dt <= tau <= max_delay.
"""
from __future__ import annotations

import math
from collections import deque

import torch


def catmull_rom_weights(s: torch.Tensor) -> torch.Tensor:
    """Weights for lags (k-1, k, k+1, k+2) at fractional offset s in [0, 1).
    Returns tensor with trailing dim 4."""
    s2, s3 = s * s, s * s * s
    return torch.stack([
        0.5 * (-s3 + 2 * s2 - s),
        0.5 * (3 * s3 - 5 * s2 + 2),
        0.5 * (-3 * s3 + 4 * s2 + s),
        0.5 * (s3 - s2),
    ], dim=-1)


class DelayLine:
    def __init__(self, dt: float, max_delay: float, batch: int, *,
                 dtype=torch.float64, device="cpu", differentiable: bool = False):
        self.dt = float(dt)
        self.max_delay = float(max_delay)
        self.batch = batch
        self.dtype = dtype
        self.device = torch.device(device)
        self.differentiable = differentiable
        # need lags up to floor(max_delay/dt) + 2
        self.L = int(math.ceil(self.max_delay / self.dt)) + 4
        self.count = 0
        if differentiable:
            self._hist = deque(maxlen=self.L)
        else:
            self._buf = torch.zeros(self.L, batch, dtype=dtype, device=self.device)
            self._head = -1  # index of newest sample

    # ------------------------------------------------------------------ write
    def push(self, x: torch.Tensor) -> None:
        if self.differentiable:
            self._hist.append(x)
        else:
            self._head = (self._head + 1) % self.L
            self._buf[self._head] = x.detach()
        self.count += 1

    def fill(self, history: torch.Tensor) -> None:
        """Load past samples, history shape (B, n), oldest first, newest last
        (newest = sample at the current time)."""
        n = history.shape[1]
        if n < self.L:
            raise ValueError(f"need at least {self.L} history samples, got {n}")
        for j in range(n - self.L, n):
            self.push(history[:, j].to(self.dtype))

    def detach_(self) -> None:
        """Cut the autograd graph (truncated BPTT boundary)."""
        if self.differentiable:
            self._hist = deque((h.detach() for h in self._hist), maxlen=self.L)

    def to_tensor(self) -> torch.Tensor:
        """Stored window as (B, L), oldest first (detached copy in ring mode)."""
        if self.differentiable:
            return torch.stack(list(self._hist), dim=1)
        idx = [(self._head - j) % self.L for j in range(self.L - 1, -1, -1)]
        return self._buf[idx].T.clone()

    # ------------------------------------------------------------------- read
    def _lag(self, j: int) -> torch.Tensor:
        if self.differentiable:
            return self._hist[-1 - j]
        return self._buf[(self._head - j) % self.L]

    def prepare(self, tau: torch.Tensor):
        """Precompute integer lags + interpolation weights for delays tau.
        Delays are constant within a rollout, so call once per rollout (the
        returned weights carry the autograd dependence on tau)."""
        real = torch.empty(0, dtype=self.dtype).real.dtype
        tau = torch.as_tensor(tau, device=self.device).to(real)
        lo, hi = self.dt, (self.L - 3) * self.dt
        if (tau.detach() < lo - 1e-12).any() or (tau.detach() > hi + 1e-12).any():
            raise ValueError(f"delays must lie in [{lo}, {hi}], got {tau}")
        pos = tau / self.dt
        k = torch.floor(pos.detach()).clamp(1, self.L - 3)
        s = pos - k  # differentiable in tau
        w = catmull_rom_weights(s)  # (..., 4)
        k = k.long()
        shared = tau.dim() == 1
        if shared:
            return ("shared", [int(v) for v in k.tolist()], w)
        return ("batch", k, w)  # k: (B, m), w: (B, m, 4)

    def read(self, prep) -> torch.Tensor:
        """Delayed values, shape (B, m)."""
        kind, k, w = prep
        if self.count < self.L:
            raise RuntimeError("history not filled; call fill() or warm up first")
        if kind == "shared":
            cols = []
            for i, ki in enumerate(k):
                pts = torch.stack([self._lag(ki - 1), self._lag(ki),
                                   self._lag(ki + 1), self._lag(ki + 2)], dim=-1)
                cols.append((pts * w[i].to(pts.dtype)).sum(-1))
            return torch.stack(cols, dim=-1)
        # per-batch delays: gather from the window
        offs = torch.arange(-1, 3, device=self.device)
        lags = k.unsqueeze(-1) + offs  # (B, m, 4)
        B, m, _ = lags.shape
        if self.differentiable:
            win = torch.stack(list(self._hist), dim=1)  # (B, L) oldest..newest
            idx = (self.L - 1 - lags).reshape(B, -1)
            pts = torch.gather(win, 1, idx).reshape(B, m, 4)
        else:
            ridx = (self._head - lags) % self.L  # (B, m, 4)
            bidx = torch.arange(B, device=self.device).view(B, 1, 1).expand_as(ridx)
            pts = self._buf[ridx, bidx]
        return (pts * w.to(pts.dtype)).sum(-1)
