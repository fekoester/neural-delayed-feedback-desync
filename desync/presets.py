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
    # Popovych, Hauptmann, Tass, PRL 94, 164102 (2005) [full text read]:
    # dZ_j/dt = (a_j + i w_j - |Z_j|^2) Z_j + C Zbar + S, a_j = 1, C = 1,
    # w_j Gaussian, mean 2 pi/5 (T = 5), sd 0.1; N = 100 (and 900);
    # global stimulation S = K Zbar^2 conj(Zbar(t - tau)), K up to 150, tau = T.
    "pht2005_sl": dict(base="stuart_landau", w0=2 * math.pi / 5, sigma=0.1, K=1.0,
                       mu=1.0, alpha=0.0, D=0.0, beta=0.0, N=100, dt=0.01,
                       diffusive=False, freq="gaussian"),
    # Their phase model, Eq. (4): psi_j' = w_j + C R sin(Theta - psi_j)
    #   + K R^2(t) R(t-tau) sin(2 Theta(t) - Theta(t-tau) - psi_j)   (= our H_u = S)
    "pht2005_phase": dict(base="kuramoto", w0=2 * math.pi / 5, sigma=0.1, K=1.0, D=0.0,
                          beta=0.0, N=100, dt=0.01, freq="gaussian"),
    # Rosenblum & Pikovsky, PRL 92, 114102 (2004) [full text read], Eq. (1):
    # identical HR neurons, I = 3, N = 2000, eps = eps_f = 0.08, direct feedback
    # eps_f X(t - tau), tau = 147 ~ T/2 (chaotic bursting).
    "rp2004_hr": dict(base="hindmarsh_rose", I_mean=3.0, I_sd=0.0, eps=0.08, r=0.006,
                      s=4.0, xR=-1.56, D=0.0, N=2000, dt=0.05, random_I=False,
                      period_guess=294.0),
}


def make_system(name, B, N=None, *, dtype=torch.float64, device="cpu",
                generator=None, **over):
    p = dict(PRESETS[name])
    p.update(over)
    base = p.pop("base", name)
    N = N or p.get("N")
    kw = dict(dtype=dtype, device=device)
    info = dict(name=name, dt=p["dt"], params={k: v for k, v in p.items()
                                               if not torch.is_tensor(v)})
    if base == "kuramoto":
        om = p.get("omega")
        if om is None and p.get("freq") == "gaussian":
            om = fq.gaussian(B, N, p["w0"], p["sigma"], random=not p.get("quantiles", True), generator=generator,
                             **kw)
        if om is None:
            om = fq.lorentzian(B, N, p["w0"], p["Delta"], random=not p["quantiles"],
                               cutoff=p["cutoff"], generator=generator, **kw)
        sysm = S.Kuramoto(om, p["K"], p["D"], p["beta"])
        info.update(w0=p["w0"], period=2 * math.pi / p["w0"])
        if "Delta" in p:
            info.update(K_c=2 * p["Delta"])
    elif base == "ott_antonsen":
        sysm = S.OttAntonsen(B, p["w0"], p["Delta"], p["K"], p["D"], p["beta"], **kw)
        info.update(w0=p["w0"], period=2 * math.pi / p["w0"], K_c=2 * p["Delta"])
    elif base == "stuart_landau":
        om = p.get("omega")
        if om is None and p.get("freq") == "gaussian":
            om = fq.gaussian(B, N, p["w0"], p["sigma"], generator=generator, **kw)
        if om is None:
            om = fq.lorentzian(B, N, p["w0"], p["Delta"], generator=generator, **kw)
        sysm = S.StuartLandau(om, p["K"], p["mu"], p["alpha"], p["D"], p["beta"],
                              diffusive=p.get("diffusive", True))
        info.update(w0=p["w0"], period=2 * math.pi / p["w0"])
    elif base == "bvdp":
        I = p.get("I")
        if I is None:
            I = fq.gaussian(B, N, p["I_mean"], p["I_sd"], random=p["random_I"],
                            generator=generator, **kw)
        sysm = S.BonhoefferVanDerPol(I, p["eps"], p["a"], p["b"], p["c"], p["D"])
        info.update(period=p["period_guess"], w0=2 * math.pi / p["period_guess"])
    elif base == "hindmarsh_rose":
        I = p.get("I")
        if I is None:
            I = fq.gaussian(B, N, p["I_mean"], p["I_sd"], random=p["random_I"],
                            generator=generator, **kw)
        sysm = S.HindmarshRose(I, p["eps"], p["r"], p["s"], p["xR"], p["D"])
        info.update(period=p["period_guess"], w0=2 * math.pi / p["period_guess"])
    else:
        raise KeyError(name)
    return sysm, info
