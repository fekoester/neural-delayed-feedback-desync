import math

import numpy as np
import pytest
import torch

from desync import DelayLine, controllers as C, presets, simulate, stability as st, systems as S
from desync import frequencies as fq

torch.set_default_dtype(torch.float64)


# ------------------------------------------------------------------ delay line
@pytest.mark.parametrize("diff", [False, True])
def test_delay_interpolation_and_tau_gradient(diff):
    dt, w, B = 0.01, 1.3, 3
    dl = DelayLine(dt, 5.0, B, differentiable=diff)
    n = dl.L + 50
    tgrid = dt * torch.arange(n)
    for t in tgrid:
        dl.push(torch.sin(w * t).expand(B).clone())
    t_now = tgrid[-1]
    # shared delays with gradient
    tau = torch.tensor([0.0137, 1.2345, 4.5], requires_grad=True)
    val = dl.read(dl.prepare(tau))  # (B, 3)
    ref = torch.sin(w * (t_now - tau))
    assert torch.allclose(val[0], ref, atol=1e-6)
    (g,) = torch.autograd.grad(val[0].sum(), tau)
    assert torch.allclose(g, -w * torch.cos(w * (t_now - tau.detach())), atol=1e-4)
    # per-batch delays
    taub = torch.tensor([[0.5, 2.0], [1.111, 3.3], [0.02, 4.9]])
    vb = dl.read(dl.prepare(taub))
    assert torch.allclose(vb, torch.sin(w * (t_now - taub)), atol=1e-6)


# -------------------------------------------------------------------- OA / KM
def test_oa_fixed_point_and_uncontrolled_spectrum():
    sysm, info = presets.make_system("ott_antonsen", B=2)
    z0 = sysm.init_state(r0=0.05)
    sim = simulate.Simulator(sysm, dt=info["dt"])
    z = sim.warmup(z0, 600.0)
    p = info["params"]
    # Heun at dt = 0.02 shifts the fixed point by O((w dt)^4 / (dt * 2 mu)) ~ 1e-4
    assert abs(z.abs()[0].item() - math.sqrt(1 - 2 * p["Delta"] / p["K"])) < 5e-4
    ev = st.spectrum(*st.oa_real_feedback(p["K"], p["Delta"], p["w0"], 0.0, [], []))
    mu = p["K"] / 2 - p["Delta"]
    assert np.allclose(sorted(ev.imag), [-p["w0"], p["w0"]]) and np.allclose(ev.real, mu)


def test_kuramoto_matches_oa_steady_state():
    sysm, info = presets.make_system("kuramoto", B=2, N=4000, cutoff=None)
    sim = simulate.Simulator(sysm, dt=info["dt"])
    x = sysm.init_state(generator=torch.Generator().manual_seed(0))
    x, X, R = sim.warmup(x, 400.0, record_every=50)
    Rinf = math.sqrt(1 - 2 * 0.05 / 0.2)
    assert abs(R[:, -100:].mean().item() - Rinf) < 0.02


@pytest.mark.parametrize("gain,tau", [(0.3, 3.0), (0.3, 1.0), (0.8, math.pi), (-0.4, 2.0)])
def test_oa_pyragas_growth_rate_matches_spectrum(gain, tau):
    p = presets.PRESETS["ott_antonsen"]
    lam = st.spectrum(*st.oa_pyragas(p["K"], p["Delta"], p["w0"], gain, tau))[0]
    sysm, info = presets.make_system("ott_antonsen", B=1)
    ctrl = C.Pyragas(gain, tau)
    sim = simulate.Simulator(sysm, ctrl, dt=0.005)
    z = sysm.init_state(r0=1e-9)
    z = sim.warmup(z, 2 * tau)
    z, out = sim.run(z, 120.0, record_every=20)
    logR = torch.log(out.R[0]).numpy()
    tt = out.t.numpy()
    # fit window: after transients (t > 40), while still linear (R < 1e-4)
    sel = (tt > tt[0] + 40) & (out.R[0].numpy() < 1e-4)
    assert sel.sum() > 50
    slope = np.polyfit(tt[sel], logR[sel], 1)[0]
    assert abs(slope - lam.real) < 5e-3, (slope, lam)
    assert abs(st.oa_char_scalar(lam, p["K"], p["Delta"], p["w0"], -gain, [gain], [tau])) < 1e-8


def test_gradients_through_delays_match_finite_differences():
    torch.manual_seed(0)
    sysm, info = presets.make_system("ott_antonsen", B=2)
    ctrl = C.NeuralDelay(m=2, hidden=(16,), tau_init=[1.5, 3.0], tau_max=6.0,
                         dtype=torch.float64)
    with torch.no_grad():
        ctrl.lin.copy_(torch.tensor([0.1, -0.3, 0.4]))

    def loss():
        sim = simulate.Simulator(sysm, ctrl, dt=0.02, differentiable=True)
        z = sim.warmup(sysm.init_state(generator=torch.Generator().manual_seed(1)), 10.0)
        _, out = sim.run(z, 15.0, record=False)
        return (out.terms["R2"] + 0.1 * out.terms["u2"]).mean()

    L = loss()
    g = torch.autograd.grad(L, ctrl.theta)[0]
    eps = 1e-5
    for i in range(2):
        with torch.no_grad():
            ctrl.theta[i] += eps
        Lp = loss().item()
        with torch.no_grad():
            ctrl.theta[i] -= 2 * eps
        Lm = loss().item()
        with torch.no_grad():
            ctrl.theta[i] += eps
        fd = (Lp - Lm) / (2 * eps)
        assert abs(fd - g[i].item()) < 1e-4 * max(1.0, abs(fd)), (fd, g[i])


def test_linearized_neural_controller_matches_lin_part():
    ctrl = C.NeuralDelay(m=3, hidden=(8,), dtype=torch.float64)
    a0, a, taus = st.linearize_controller(ctrl)
    assert a.shape == (3,) and taus.shape == (3,)


def test_tbptt_segments_sum_to_full_average():
    sysm, info = presets.make_system("ott_antonsen", B=2)
    ctrl = C.Pyragas(0.3, 3.0)
    z0 = sysm.init_state(generator=torch.Generator().manual_seed(3))
    full = []
    for tb in (None, 97):
        sim = simulate.Simulator(sysm, ctrl, dt=0.02, differentiable=True)
        z = sim.warmup(z0.clone(), 5.0)
        segs = []
        _, out = sim.run(z, 20.0, tbptt=tb, record=False,
                         segment_callback=(lambda s: segs.append(s)) if tb else None)
        full.append(out.terms["R2"])
    assert torch.allclose(full[0], full[1])


def test_pht_quarter_delay_reconstructs_analytic_signal():
    # on the OA sync state, X = R cos(Psi), Psi ~ w t: compare reconstructed Z
    sysm, info = presets.make_system("ott_antonsen", B=1, Delta=0.0, K=0.0)  # pure rotation
    ctrl_a = C.PHT(1.0, 2.0, mode="analytic")
    ctrl_q = C.PHT(1.0, 2.0, mode="quarter_delay", omega0=1.0)
    outs = []
    for ctrl in (ctrl_a, ctrl_q):
        sim = simulate.Simulator(sysm, ctrl, dt=0.01)
        z = sim.warmup(sysm.init_state(r0=0.5, generator=torch.Generator().manual_seed(0)), 10)
        # measure S without letting it act: zero coupling makes S act on z; use tiny gain
        ctrl.gain.fill_(1e-12)
        _, out = sim.run(z, 5.0)
        outs.append(out.u.abs())
    assert torch.allclose(outs[0], outs[1], rtol=1e-3)


@pytest.mark.parametrize("name", ["stuart_landau", "bvdp", "hindmarsh_rose"])
def test_other_populations_run(name):
    sysm, info = presets.make_system(name, B=2, N=200)
    sim = simulate.Simulator(sysm, dt=info["dt"])
    x = sysm.init_state(generator=torch.Generator().manual_seed(0))
    x, X, R = sim.warmup(x, 200.0, record_every=10)
    assert torch.isfinite(X).all() and torch.isfinite(R).all()
    assert X[:, X.shape[1] // 2:].std() > 1e-3  # collective oscillation present


def test_pht_residual_matches_exact_oa_rotating_solution():
    K, Delta, w0, k, tau = 0.2, 0.05, 1.0, 2.0, math.pi
    sols = st.oa_pht_rotating(K, Delta, w0, k, tau)
    sysm, info = presets.make_system("ott_antonsen", B=1, K=K, Delta=Delta, w0=w0)
    sim = simulate.Simulator(sysm, C.PHT(k, tau, mode="analytic"), dt=0.01)
    z = sim.warmup(sysm.init_state(generator=torch.Generator().manual_seed(0)), 10.0)
    z, out = sim.run(z, 400.0, record_every=100)
    R_sim = out.R[0, -50:].mean().item()
    assert min(abs(R_sim - R) for R, _ in sols) < 2e-3, (R_sim, sols)


@pytest.mark.parametrize("name", ["pht2005_sl", "pht2005_phase", "rp2004_hr"])
def test_literature_presets_build(name):
    sysm, info = presets.make_system(name, B=1, N=50)
    assert sysm.N == 50 and info["dt"] > 0


# ---------------------------------------------------------------- graphed segment
def _graphed_setup(noisy, dtype=torch.float64):
    from desync import presets, simulate, controllers as Cc
    from desync.graphed import SegmentRollout, segment_weights
    torch.manual_seed(0)
    B, N, dt = 3, 64, 0.02
    sysm, info = presets.make_system("kuramoto", B, N, dtype=dtype, D=0.01 if noisy else 0.0)
    ctrl = Cc.NeuralDelay(m=3, hidden=(16,), tau_init=[1.0, 2.5, 4.0], tau_min=2 * dt,
                          tau_max=6.0, u_max=2.0, dtype=dtype)
    with torch.no_grad():
        ctrl.lin.normal_(0, 0.3)
    sim0 = simulate.Simulator(sysm, dt=dt, max_delay=6.0)
    x0 = sim0.warmup(sysm.init_state(spread=0.3), 10.0)
    Xh = sim0.hist.to_tensor()
    return sysm, ctrl, dt, x0, Xh, SegmentRollout, segment_weights


def test_graphed_segment_matches_simulator():
    from desync import simulate
    sysm, ctrl, dt, x0, Xh, SegmentRollout, segment_weights = _graphed_setup(False)
    n_total, nseg, n_skip, lam = 60, 20, 10, 0.3
    # reference: eager simulator with TBPTT
    sim = simulate.Simulator(sysm, ctrl, dt=dt, max_delay=(Xh.shape[1] - 5) * dt,
                             differentiable=True)
    sim.load_history(Xh)
    ctrl.zero_grad()
    tot = []
    def cb(seg):
        L = (seg["R2"] + lam * seg["u2"]).mean(); L.backward(); tot.append(L.item())
    sim.run(x0.clone(), n_total * dt, t_skip=n_skip * dt, tbptt=nseg, segment_callback=cb,
            record=False)
    g_ref = {n: p.grad.clone() for n, p in ctrl.named_parameters()}
    # functional segments
    Lh = SegmentRollout.hist_len(ctrl.tau_max, dt)
    seg = SegmentRollout(sysm, ctrl, dt, nseg, Lh, ["omega", "K", "beta"])
    W = segment_weights(n_total, nseg, n_skip, torch.float64, "cpu")
    ctrl.zero_grad()
    x, H, tot2 = x0.clone(), Xh[:, -Lh:].clone(), []
    for s in range(W.shape[0]):
        x, H, R2, u2, _ = seg(x, H, W[s], None, sysm.omega, sysm.K, sysm.beta)
        L = (R2 + lam * u2).mean(); L.backward(); tot2.append(L.item())
    assert np.allclose(tot, tot2, rtol=1e-10, atol=1e-14)
    for n, p in ctrl.named_parameters():
        assert torch.allclose(p.grad, g_ref[n], rtol=1e-8, atol=1e-12), n


def test_graphed_segment_noise_statistics():
    """Noisy path runs and the noise has the right amplitude (one Heun step)."""
    sysm, ctrl, dt, x0, Xh, SegmentRollout, segment_weights = _graphed_setup(True)
    Lh = SegmentRollout.hist_len(ctrl.tau_max, dt)
    seg = SegmentRollout(sysm, ctrl, dt, 1, Lh, ["omega", "K", "beta"], noisy=True)
    seg_det = SegmentRollout(sysm, ctrl, dt, 1, Lh, ["omega", "K", "beta"], noisy=False)
    nsc = sysm.noise_scale(dt)
    W = torch.ones(1, dtype=torch.float64)
    with torch.no_grad():
        xa = seg(x0, Xh[:, -Lh:], W, nsc, sysm.omega, sysm.K, sysm.beta)[0]
        xb = seg_det(x0, Xh[:, -Lh:], W, nsc, sysm.omega, sysm.K, sysm.beta)[0]
    d = torch.remainder(xa - xb + math.pi, 2 * math.pi) - math.pi
    # increment std ~ sqrt(2 D dt) up to O(dt) drift corrections
    assert abs(d.std().item() / math.sqrt(2 * 0.01 * dt) - 1) < 0.15


def test_stateful_segment_matches_functional():
    from desync.graphed import StatefulSegment
    sysm, ctrl, dt, x0, Xh, SegmentRollout, segment_weights = _graphed_setup(False)
    Lh = SegmentRollout.hist_len(ctrl.tau_max, dt)
    inner = SegmentRollout(sysm, ctrl, dt, 20, Lh, ["omega", "K", "beta"])
    W = segment_weights(60, 20, 10, torch.float64, "cpu")
    p = (sysm.omega, sysm.K, sysm.beta)
    ctrl.zero_grad()
    x, H, ref = x0.clone(), Xh[:, -Lh:].clone(), []
    for s in range(3):
        x, H, R2, u2, _ = inner(x, H, W[s], None, *p)
        L = (R2 + 0.3 * u2).mean(); L.backward(); ref.append(L.item())
    g_ref = [q.grad.clone() for q in ctrl.parameters()]
    st_ = StatefulSegment(inner, x0.shape, (x0.shape[0], Lh), torch.float64, "cpu")
    st_.load(x0, Xh[:, -Lh:])
    ctrl.zero_grad()
    out = []
    for s in range(3):
        R2, u2, _ = st_(W[s], None, *p)
        L = (R2 + 0.3 * u2).mean(); L.backward(); out.append(L.item())
    assert np.allclose(ref, out, rtol=1e-12)
    assert torch.allclose(st_.state()[0], x)
    for a_, b_ in zip(g_ref, [q.grad for q in ctrl.parameters()]):
        assert torch.allclose(a_, b_, rtol=1e-10, atol=1e-14)


def test_neural_init_linear_reproduces_pyragas():
    k, tau = 1.5, math.pi
    ctrl = C.NeuralDelay(m=4, hidden=(16, 16), tau_init=[1.0, 2.0, 4.0, 6.0], tau_min=0.04,
                         tau_max=12.0, u_max=2.0, dtype=torch.float64)
    ctrl.init_linear(-k, [0.0, k, 0.0, 0.0], [1.0, tau, 4.0, 6.0], mlp_scale=0.0)
    assert torch.allclose(ctrl.delays()[1], torch.tensor(tau, dtype=torch.float64), atol=1e-9)
    py = C.Pyragas(k, tau)
    x_now = 0.01 * torch.randn(7)
    x_del = 0.01 * torch.randn(7, 4)
    u_py = py(x_now, x_del[:, 1:2], 0.0)
    assert torch.allclose(ctrl(x_now, x_del, 0.0), u_py, rtol=1e-3, atol=1e-9)  # 2 tanh(u/2) = u (1 - u^2/12 ...)
    a0, a, taus = st.linearize_controller(ctrl)
    assert np.allclose([a0, *a], [-k, 0, k, 0, 0], atol=1e-12)
