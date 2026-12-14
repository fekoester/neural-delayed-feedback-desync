r"""CUDA-graph-capturable closed-loop rollout of one TBPTT segment.

Why: at the batch sizes used for training (B ~ 32, N ~ 1e3-1e4) every
integration step is a few dozen tiny kernels, and the eager loop is bound by
kernel-launch latency (ROCm/HIP ~ 10-20 us per launch), not by arithmetic.
Capturing a whole segment of n steps -- forward AND backward -- as one graph
with ``torch.cuda.make_graphed_callables`` replays it with a single launch.

Semantics are identical to ``Simulator.run`` (same step order, Heun scheme,
zero-order-hold control, Catmull-Rom delay readout), but written without any
host synchronisation and with static shapes:

  * the delay line is functional: S = [H | X_0 | X_1 | ...] grows by one
    column per step (torch.cat, out of place), and delayed samples are read
    with index_select at indices computed on the device from the learnable
    delays, so tau can change between replays without re-capture;
  * per-step loss weights ``wts`` (n,) are an input, so the same graph serves
    every segment of an episode (t_skip masking, 1/n_avg normalisation);
  * system parameters (e.g. omega, K, beta) are inputs, so each replay can
    use a fresh batch of bank states;
  * outputs other than the loss terms are detached (TBPTT boundary).

Usage (see scripts/train.py --graph):
    seg = SegmentRollout(system, ctrl, dt, n_steps, hist_len, ["omega", "K", "beta"], noisy)
    g = torch.cuda.make_graphed_callables(seg, (x, H, wts, nsc, omega, K, beta))
    xT, HT, R2, u2, Rrec = g(x, H, wts, nsc, omega, K, beta)
    ((R2 + lam * u2).mean()).backward()       # replays the backward graph
Each replay must be followed by its backward before the next replay (static
activation buffers), which is exactly the TBPTT pattern.

``StatefulSegment`` keeps the oscillator state and history in persistent
buffers and hands them from one segment to the next *inside* the captured
graph (clone at entry, copy_ at exit). The host then only writes fresh
episode starts into graph memory (``load``). This sidesteps a ROCm 6.4 fault
(HSA 0x1016 in the second backward replay) seen when graph outputs were fed
back as graph inputs from outside.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .delay import catmull_rom_weights


class SegmentRollout(nn.Module):
    def __init__(self, system, ctrl, dt, n_steps, hist_len, param_names=(),
                 noisy=False, record_every=0):
        super().__init__()
        self.sys = system  # plain object; its per-batch parameters are swapped per call
        self.ctrl = ctrl   # registered submodule -> its parameters get gradients
        self.dt, self.n, self.L = float(dt), int(n_steps), int(hist_len)
        self.param_names = tuple(param_names)
        self.noisy, self.record_every = bool(noisy), int(record_every)

    @staticmethod
    def hist_len(max_delay, dt):
        """Same window length as DelayLine."""
        return int(math.ceil(max_delay / dt)) + 4

    def _drift(self, x, u):
        return self.sys.drift(x, u)

    def forward(self, x, H, wts, nsc, *params):
        for name, p in zip(self.param_names, params):
            setattr(self.sys, name, p)
        B, L, dt = H.shape[0], self.L, self.dt
        tau = self.ctrl.delays()                          # (m,)
        pos = tau / dt
        k = torch.floor(pos.detach()).clamp(1, L - 3)
        w = catmull_rom_weights(pos - k).to(H.dtype)      # (m, 4), carries d/dtau
        offs = torch.arange(-1, 3, device=H.device)       # on-device: capture-safe
        lags = k.long().unsqueeze(-1) + offs              # (m, 4)
        m = lags.shape[0]
        S = H
        R2 = H.new_zeros(B)
        u2 = H.new_zeros(B)
        rec = []
        for j in range(self.n):
            X = self.sys.observe(x)
            S = torch.cat([S, X.unsqueeze(1)], 1)          # newest sample = X(t)
            idx = (S.shape[1] - 1) - lags                 # (m, 4) device indices
            pts = S.index_select(1, idx.reshape(-1)).view(B, m, 4)
            xdel = (pts * w).sum(-1)                      # (B, m)
            u = self.ctrl(X, xdel, 0.0)
            R = self.sys.order_parameter(x)
            R2 = R2 + wts[j] * R * R
            u2 = u2 + wts[j] * u * u
            if self.record_every and j % self.record_every == 0:
                rec.append(R.detach())
            # stochastic Heun, zero-order hold on u (as Simulator.step)
            f1 = self._drift(x, u)
            if self.noisy:
                dW = nsc * torch.randn(x.shape, dtype=x.dtype, device=x.device)
                xp = x + dt * f1 + dW
            else:
                xp = x + dt * f1
            f2 = self._drift(xp, u)
            xn = x + 0.5 * dt * (f1 + f2)
            if self.noisy:
                xn = xn + dW
            x = self.sys.postprocess(xn)
        Rrec = torch.stack(rec, 1) if rec else R2.detach().unsqueeze(1)
        return x.detach(), S[:, -L:].detach().contiguous(), R2, u2, Rrec


def segment_weights(n_total, n_seg_steps, n_skip, dtype, device):
    """Per-segment loss weights: 1/n_avg after the skip, 0 before / past the end.
    Returns tensor (n_segments, n_seg_steps)."""
    n_segments = -(-n_total // n_seg_steps)
    g = torch.arange(n_segments * n_seg_steps, device=device)
    n_avg = max(n_total - n_skip, 1)
    w = ((g >= n_skip) & (g < n_total)).to(dtype) / n_avg
    return w.view(n_segments, n_seg_steps)


class StatefulSegment(nn.Module):
    """Segment rollout whose (x, H) live in buffers carried across replays.
    forward(wts, nsc, *params) -> (R2, u2, Rrec); call load(x, H) to start an
    episode and state() to read the current (x, H)."""

    def __init__(self, inner: SegmentRollout, x_shape, H_shape, dtype, device):
        super().__init__()
        self.inner = inner
        self.register_buffer("x_buf", torch.zeros(x_shape, dtype=dtype, device=device))
        rdt = torch.empty(0, dtype=dtype).real.dtype
        self.register_buffer("H_buf", torch.zeros(H_shape, dtype=rdt, device=device))

    @torch.no_grad()
    def load(self, x, H):
        self.x_buf.copy_(x)
        self.H_buf.copy_(H)

    def state(self):
        return self.x_buf, self.H_buf

    def forward(self, wts, nsc, *params):
        x0, H0 = self.x_buf.clone(), self.H_buf.clone()   # saved tensors never alias the buffers
        xT, HT, R2, u2, Rrec = self.inner(x0, H0, wts, nsc, *params)
        with torch.no_grad():
            self.x_buf.copy_(xT)
            self.H_buf.copy_(HT)
        return R2, u2, Rrec
