import math

import torch

from desync import controllers as C
from desync import simulate
from desync.systems import OANoise


def _run(ctrl, beta, T=3.0, B=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    sysm = OANoise(B, 1.0, 0.05, 0.2, 2000, beta=beta, dtype=torch.float64)
    sim = simulate.Simulator(sysm, ctrl, dt=0.02, generator=gen, max_delay=2 * math.pi + 0.1)
    with torch.no_grad():
        z = sysm.init_state(generator=gen)
        z = sim.warmup(z, 2 * math.pi + 0.2)
        z = z[0] if isinstance(z, tuple) else z
        _, ro = sim.run(z, T, record_every=5)
    return ro


def test_beta_identified_from_synchrony():
    B = 8
    beta = 2 * math.pi * (torch.arange(B, dtype=torch.float64) + 0.3) / B
    c = C.CertaintyEquivalence(M=32, q_mult=1.0)
    _run(c, beta, B=B)
    err = torch.angle(torch.polar(torch.ones(B, dtype=torch.float64), c.beta_hat - beta)).abs()
    assert float(err.max()) < 2 * math.pi / 32 + 1e-9  # within one grid cell


def test_desynchronizes_like_oracle():
    B = 8
    beta = 2 * math.pi * (torch.arange(B, dtype=torch.float64) + 0.3) / B
    ro_o = _run(C.CertaintyEquivalence(betas=beta.reshape(B, 1), q_mult=1.0), beta, T=6.0, B=B)
    ro_a = _run(C.CertaintyEquivalence(M=32, q_mult=1.0), beta, T=6.0, B=B)
    assert float(ro_o.R[:, -1].max()) < 0.1
    assert float(ro_a.R[:, -1].max()) < 0.1



def test_joint_beta_w0_bank_identifies_frequency():
    """True plant w0 = 0.8, nominal 1.0: the joint (beta, w0) bank picks w0_hat near 0.8 and desynchronizes."""
    B = 8
    beta = 2 * math.pi * (torch.arange(B, dtype=torch.float64) + 0.3) / B
    gen = torch.Generator().manual_seed(0)
    sysm = OANoise(B, 0.8, 0.05, 0.2, 2000, beta=beta, dtype=torch.float64)
    c = C.CertaintyEquivalence(M=32, q_mult=1.0, w0_grid=[0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
    sim = simulate.Simulator(sysm, c, dt=0.02, generator=gen, max_delay=2 * math.pi + 0.1)
    with torch.no_grad():
        z = sysm.init_state(generator=gen)
        z = sim.warmup(z, 2 * math.pi + 0.2)
        z = z[0] if isinstance(z, tuple) else z
        _, ro = sim.run(z, 10.0, record_every=5)
    assert float(ro.R[:, -1].max()) < 0.1
    assert float((c.w0_hat - 0.8).abs().median()) <= 0.1 + 1e-9
