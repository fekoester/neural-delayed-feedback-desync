r"""Natural-frequency samplers. All return tensors of shape (B, N).

Deterministic quantile sampling ("conformal" Lorentzian) removes sampling noise
of the frequency distribution, so finite-N fluctuations come only from the
dynamics / noise. For a Lorentzian g(w) = (Delta/pi) / ((w-w0)^2 + Delta^2):

    w_j = w0 + Delta * tan(pi/2 * (2j - N - 1)/(N + 1)),  j = 1..N
"""
from __future__ import annotations

import math

import torch


def _as_col(v, B, dtype, device):
    v = torch.as_tensor(v, dtype=dtype, device=device)
    return v.reshape(-1, 1).expand(B, 1) if v.numel() in (1, B) else v


def lorentzian(B, N, w0, delta, *, random=False, cutoff=None, generator=None,
               dtype=torch.float64, device="cpu"):
    """cutoff: optional truncation |w - w0| <= cutoff*delta (resampled /
    clipped quantiles) to avoid extremely fast oscillators."""
    w0 = _as_col(w0, B, dtype, device)
    delta = _as_col(delta, B, dtype, device)
    if random:
        u = torch.rand(B, N, generator=generator, dtype=dtype, device=device)
    else:
        j = torch.arange(1, N + 1, dtype=dtype, device=device)
        u = (j / (N + 1)).expand(B, N)
    if cutoff is not None:  # map u into the central mass of the truncated law
        a = math.atan(cutoff) / math.pi
        u = 0.5 - a + 2 * a * u
    return w0 + delta * torch.tan(math.pi * (u - 0.5))


def gaussian(B, N, w0, sigma, *, random=False, generator=None,
             dtype=torch.float64, device="cpu"):
    w0 = _as_col(w0, B, dtype, device)
    sigma = _as_col(sigma, B, dtype, device)
    if random:
        z = torch.randn(B, N, generator=generator, dtype=dtype, device=device)
    else:
        j = torch.arange(1, N + 1, dtype=dtype, device=device)
        z = math.sqrt(2) * torch.erfinv(2 * j / (N + 1) - 1).expand(B, N)
    return w0 + sigma * z


def uniform(B, N, lo, hi, *, random=False, generator=None,
            dtype=torch.float64, device="cpu"):
    lo = _as_col(lo, B, dtype, device)
    hi = _as_col(hi, B, dtype, device)
    if random:
        u = torch.rand(B, N, generator=generator, dtype=dtype, device=device)
    else:
        u = (torch.arange(N, dtype=dtype, device=device) / max(N - 1, 1)).expand(B, N)
    return lo + (hi - lo) * u
