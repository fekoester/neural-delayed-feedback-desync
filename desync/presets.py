r"""Default parameter sets. Literature-derived values for BvdP / HR are
filled in from docs/baseline_models.md (see source notes there).

make_system(name, B, N, **overrides) -> (system, info) where info holds the
recommended dt, the mean angular frequency w0 (for PHT quarter delay / delay
initialisation) and the uncoupled period.
"""
from __future__ import annotations

import math

import torch

from . import frequencies as fq
from . import systems as S

PRESETS = {
    # Phase oscillators, Lorentzian frequencies (OA-exact in N -> inf).
    # K_c = 2 Delta = 0.1; K = 0.2 = 2 K_c; OA sync state R* = sqrt(1-2Delta/K) = 0.707.
    "kuramoto": dict(w0=1.0, Delta=0.05, K=0.2, D=0.0, beta=0.0, N=1000, dt=0.02,
                     quantiles=True, cutoff=None),
    "ott_antonsen": dict(w0=1.0, Delta=0.05, K=0.2, D=0.0, beta=0.0, dt=0.02),
    "stuart_landau": dict(w0=1.0, Delta=0.05, K=0.2, mu=1.0, alpha=0.0, D=0.0,
                          beta=0.0, N=1000, dt=0.02),
    # Krylov, Dylov, Rosenblum, Chaos 30, 033126 (2020), Eqs. (1)-(2) + code
    # (cviaai/RL-DBS); see docs/baseline_models.md. They integrate with RK4 at
    # dt = 0.2 (BvdP) / 0.1 (HR); we use Heun at a smaller step.
    # eps = 0.03: regular collective oscillation (0.02: chaotic collective mode).
    "bvdp": dict(I_mean=0.6, I_sd=0.1, eps=0.03, a=0.7, b=0.8, c=0.1, D=0.0, N=1000,
                 dt=0.05, random_I=False, period_guess=32.3),
    "hindmarsh_rose": dict(I_mean=3.0, I_sd=0.02, eps=0.2, r=0.006, s=4.0, xR=-1.56,
                           D=0.0, N=5000, dt=0.05, random_I=False, period_guess=154.0),
}


def make_system(name, B, N=None, *, dtype=torch.float64, device="cpu",
                generator=None, **over):
    p = dict(PRESETS[name])
    p.update(over)
    N = N or p.get("N")
    kw = dict(dtype=dtype, device=device)
    info = dict(name=name, dt=p["dt"], params={k: v for k, v in p.items()
                                               if not torch.is_tensor(v)})
    if name == "kuramoto":
        om = p.get("omega")
        if om is None:
            om = fq.lorentzian(B, N, p["w0"], p["Delta"], random=not p["quantiles"],
                               cutoff=p["cutoff"], generator=generator, **kw)
        sysm = S.Kuramoto(om, p["K"], p["D"], p["beta"])
        info.update(w0=p["w0"], period=2 * math.pi / p["w0"], K_c=2 * p["Delta"])
    elif name == "ott_antonsen":
        sysm = S.OttAntonsen(B, p["w0"], p["Delta"], p["K"], p["D"], p["beta"], **kw)
        info.update(w0=p["w0"], period=2 * math.pi / p["w0"], K_c=2 * p["Delta"])
    elif name == "stuart_landau":
        om = p.get("omega")
        if om is None:
            om = fq.lorentzian(B, N, p["w0"], p["Delta"], generator=generator, **kw)
        sysm = S.StuartLandau(om, p["K"], p["mu"], p["alpha"], p["D"], p["beta"])
        info.update(w0=p["w0"], period=2 * math.pi / p["w0"])
    elif name == "bvdp":
        I = p.get("I")
        if I is None:
            I = fq.gaussian(B, N, p["I_mean"], p["I_sd"], random=p["random_I"],
                            generator=generator, **kw)
        sysm = S.BonhoefferVanDerPol(I, p["eps"], p["a"], p["b"], p["c"], p["D"])
        info.update(period=p["period_guess"], w0=2 * math.pi / p["period_guess"])
    elif name == "hindmarsh_rose":
        I = p.get("I")
        if I is None:
            I = fq.gaussian(B, N, p["I_mean"], p["I_sd"], random=p["random_I"],
                            generator=generator, **kw)
        sysm = S.HindmarshRose(I, p["eps"], p["r"], p["s"], p["xR"], p["D"])
        info.update(period=p["period_guess"], w0=2 * math.pi / p["period_guess"])
    else:
        raise KeyError(name)
    return sysm, info
