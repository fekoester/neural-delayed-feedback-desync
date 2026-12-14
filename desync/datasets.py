r"""Data generators. Everything is saved as torch .pt dicts (complex-safe) with
a JSON sidecar of metadata. A "bank" holds enough to resume simulation
exactly: preset name + parameter overrides, per-oscillator parameters
(omega or I), the state, and the measurement history (X, and complex Z for
controllers that use the privileged analytic mean field).

Generators
  sync_bank       synchronized (uncontrolled) states + histories: the starting
                  point of every control episode (DBS: stimulation switched on
                  in the pathological synchronized state).
  free_traces     uncontrolled X(t), R(t): statistics, spectra, period / w0.
  sysid           open-loop OU excitation u(t) -> X(t), R(t): system ID,
                  empirical linear response chi(w), world models for RL.
  baseline_sweep  closed-loop Pyragas / Rosenblum-Pikovsky / PHT over a
                  (gain, tau) grid (one grid point per batch element):
                  <R^2>, <u^2>, final R -> baseline Pareto fronts.
  oa_chart        OA spectral abscissa of the incoherent state over (gain, tau)
                  for linear delayed feedback (theory reference).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import controllers as C
from . import presets, simulate
from . import stability as st

PER_OSC = {"kuramoto": "omega", "stuart_landau": "omega", "bvdp": "I",
           "hindmarsh_rose": "I", "pht2005_sl": "omega", "pht2005_phase": "omega",
           "rp2004_hr": "I"}


def _save(obj, meta, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    meta = dict(meta, file=path.name, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    return path


def _per_osc(sysm, name):
    key = PER_OSC.get(name)
    return (key, getattr(sysm, key).detach().cpu()) if key else (None, None)


# ---------------------------------------------------------------------------
def sync_bank(name, B, N=None, *, T_trans=1000.0, max_delay=None, seed=0,
              dtype=torch.float64, device="cpu", out=None, **over):
    """B independent synchronized states (random ICs, run for T_trans) plus
    the last max_delay of measurement history."""
    g = torch.Generator(device=device).manual_seed(seed)
    sysm, info = presets.make_system(name, B, N, dtype=dtype, device=device,
                                     generator=g, **over)
    if max_delay is None:
        max_delay = 4 * (info.get("period") or 50.0)
    sim = simulate.Simulator(sysm, dt=info["dt"], max_delay=max_delay, generator=g)
    # make the complex history line too (for analytic PHT etc.)
    sim.hist_c = type(sim.hist)(sim.dt, max_delay, B, device=device,
                                dtype=torch.complex128 if dtype == torch.float64
                                else torch.complex64)
    x0 = sysm.init_state(generator=g)
    x, X, R = sim.warmup(x0, T_trans, record_every=max(1, int(1.0 / info["dt"])))
    key, arr = _per_osc(sysm, name)
    obj = dict(name=name, N=N or info["params"].get("N"), over=over, state=x.cpu(),
               X_hist=sim.hist.to_tensor().cpu(), Z_hist=sim.hist_c.to_tensor().cpu(),
               dt=info["dt"], t=sim.t, R_trace=R.cpu(), X_trace=X.cpu())
    if key:
        obj[key] = arr
    meta = dict(kind="sync_bank", name=name, B=B, N=obj["N"], T_trans=T_trans,
                max_delay=max_delay, seed=seed, info=info,
                R_final_mean=float(R[:, -50:].mean()), R_final_std=float(R[:, -50:].std()))
    if out:
        _save(obj, meta, out)
    return obj, meta


def load_bank(path_or_obj, *, idx=None, repeat=None, device="cpu", dtype=None):
    """Rebuild (system, info, state, X_hist, Z_hist) from a bank.
    idx: select a subset of batch elements; repeat: tile each selected state
    `repeat` times (e.g. one initial condition for a whole parameter grid)."""
    obj = torch.load(path_or_obj, weights_only=False) if isinstance(path_or_obj, (str, Path)) else path_or_obj
    sel = slice(None) if idx is None else torch.as_tensor(idx).reshape(-1)
    pick = lambda v: v[sel]
    state, Xh, Zh = pick(obj["state"]), pick(obj["X_hist"]), pick(obj["Z_hist"])
    over = dict(obj["over"])
    key = PER_OSC.get(obj["name"])
    if key:
        over[key] = pick(obj[key])
    if repeat:
        rep = lambda v: v.repeat_interleave(repeat, 0)
        state, Xh, Zh = rep(state), rep(Xh), rep(Zh)
        if key:
            over[key] = rep(over[key])
    B = state.shape[0]
    if dtype is not None:
        cplx = torch.complex64 if dtype == torch.float32 else torch.complex128
        state = state.to(cplx if state.is_complex() else dtype)
        Xh = Xh.to(dtype)
        Zh = Zh.to(cplx)
    if key:
        over[key] = over[key].to(device=device, dtype=dtype or over[key].dtype)
    sysm, info = presets.make_system(obj["name"], B, obj["N"], device=device,
                                     dtype=dtype or torch.float64, **over)
    return sysm, info, state.to(device), Xh.to(device), Zh.to(device)


# ---------------------------------------------------------------------------
def free_traces(name, B, N=None, *, T=2000.0, T_trans=500.0, record_dt=0.1,
                seed=0, dtype=torch.float64, device="cpu", out=None, **over):
    g = torch.Generator(device=device).manual_seed(seed)
    sysm, info = presets.make_system(name, B, N, dtype=dtype, device=device,
                                     generator=g, **over)
    sim = simulate.Simulator(sysm, dt=info["dt"], generator=g)
    x = sim.warmup(sysm.init_state(generator=g), T_trans)
    rec = max(1, int(round(record_dt / info["dt"])))
    x, X, R = sim.warmup(x, T, record_every=rec)
    Xc = (X - X.mean(1, keepdim=True)).cpu().numpy()
    f = np.fft.rfftfreq(Xc.shape[1], d=rec * info["dt"])
    P = (np.abs(np.fft.rfft(Xc, axis=1)) ** 2).mean(0)
    f_peak = float(f[1:][np.argmax(P[1:])])
    obj = dict(X=X.cpu(), R=R.cpu(), dt_rec=rec * info["dt"], freq=f, psd=P)
    meta = dict(kind="free_traces", name=name, B=B, N=N, T=T, seed=seed, info=info,
                f_peak=f_peak, w_peak=2 * math.pi * f_peak, period_peak=1 / f_peak,
                R_mean=float(R.mean()), X_std=float(X.std()))
    if out:
        _save(obj, meta, out)
    return obj, meta


def sysid(bank, *, sigmas=(0.02, 0.05, 0.1), tau_c=0.5, T=500.0, record_dt=0.05,
          per_sigma=4, seed=0, device="cpu", dtype=None, out=None):
    """Open-loop OU excitation from synchronized initial states."""
    obj_b = torch.load(bank, weights_only=False) if isinstance(bank, (str, Path)) else bank
    Bb = obj_b["state"].shape[0]
    idx = torch.arange(per_sigma) % Bb
    res = {}
    g = torch.Generator(device=device).manual_seed(seed)
    for sg in sigmas:
        sysm, info, x, Xh, _ = load_bank(obj_b, idx=idx, device=device, dtype=dtype)
        ctrl = C.OUExcitation(sg, tau_c, info["dt"])
        sim = simulate.Simulator(sysm, ctrl, dt=info["dt"], generator=g)
        rec = max(1, int(round(record_dt / info["dt"])))
        _, ro = sim.run(x, T, record_every=rec)
        res[f"sigma={sg}"] = dict(t=ro.t, u=ro.u.cpu(), X=ro.X.cpu(), R=ro.R.cpu())
    meta = dict(kind="sysid", name=obj_b["name"], sigmas=list(sigmas), tau_c=tau_c, T=T,
                per_sigma=per_sigma, record_dt=record_dt, seed=seed)
    if out:
        _save(res, meta, out)
    return res, meta


# ---------------------------------------------------------------------------
def make_controller(kind, gain, tau, info):
    if kind == "pyragas":
        return C.Pyragas(gain, tau)
    if kind == "rp":  # Rosenblum-Pikovsky u = K X(t - tau)
        g = torch.as_tensor(gain, dtype=torch.float64)
        gains = torch.stack([torch.zeros_like(g), g], -1)
        return C.LinearDelay(gains, torch.as_tensor(tau, dtype=torch.float64).reshape(-1, 1)
                             if torch.as_tensor(tau).dim() else [float(tau)])
    if kind in ("pht", "pht_analytic"):
        return C.PHT(gain, tau, mode="analytic")
    if kind == "pht_quarter":
        return C.PHT(gain, tau, mode="quarter_delay", omega0=info["w0"])
    if kind == "pht_real":  # Re S from X only (neuron models)
        return C.PHT(gain, tau, mode="quarter_delay", omega0=info["w0"], real_part=True)
    raise KeyError(kind)


def baseline_sweep(bank, kind, gains, taus, *, ic=0, T=400.0, t_skip=200.0,
                   record_dt=1.0, seed=0, device="cpu", dtype=None, out=None):
    """Closed-loop sweep over the grid gains x taus from one synchronized IC
    (bank element `ic`). Returns maps of <R^2>, <u^2>, <X^2>, final R."""
    obj_b = torch.load(bank, weights_only=False) if isinstance(bank, (str, Path)) else bank
    G, Tt = np.meshgrid(np.asarray(gains, float), np.asarray(taus, float), indexing="ij")
    gb, tb = torch.tensor(G.ravel()), torch.tensor(Tt.ravel())
    nb = gb.numel()
    sysm, info, x, Xh, Zh = load_bank(obj_b, idx=[ic], repeat=nb, device=device, dtype=dtype)
    ctrl = make_controller(kind, gb.to(device), tb.to(device), info)
    g = torch.Generator(device=device).manual_seed(seed)
    sim = simulate.Simulator(sysm, ctrl, dt=info["dt"], generator=g,
                             max_delay=(Xh.shape[1] - 5) * info["dt"])
    sim.load_history(Xh, Zh)
    rec = max(1, int(round(record_dt / info["dt"])))
    with torch.no_grad():
        _, ro = sim.run(x, T, t_skip=t_skip, record_every=rec)
    shape = G.shape
    res = dict(gains=np.asarray(gains), taus=np.asarray(taus),
               R2=ro.terms["R2"].cpu().numpy().reshape(shape),
               u2=ro.terms["u2"].cpu().numpy().reshape(shape),
               X2=ro.terms["X2"].cpu().numpy().reshape(shape),
               R_final=ro.R[:, -max(1, ro.R.shape[1] // 10):].mean(1).cpu().numpy().reshape(shape),
               R_trace=ro.R.cpu().numpy().reshape(*shape, -1), t=ro.t.numpy())
    meta = dict(kind="baseline_sweep", controller=kind, name=obj_b["name"], N=obj_b["N"],
                T=T, t_skip=t_skip, ic=ic, n_gains=len(gains), n_taus=len(taus))
    if out:
        _save(res, meta, out)
    return res, meta


def oa_chart(kind, gains, taus, *, K, Delta, w0, M=30, out=None):
    """Spectral abscissa of R = 0 (OA) for linear delayed feedback."""
    if kind == "pyragas":
        mk = lambda g, t: st.oa_pyragas(K, Delta, w0, g, t)
    elif kind == "rp":
        mk = lambda g, t: st.oa_real_feedback(K, Delta, w0, 0.0, [g], [t])
    else:
        raise KeyError(kind)
    A = st.stability_map(mk, gains, taus, M=M)
    res = dict(gains=np.asarray(gains), taus=np.asarray(taus), abscissa=A)
    meta = dict(kind="oa_chart", controller=kind, K=K, Delta=Delta, w0=w0, M=M,
                stable_fraction=float((A < 0).mean()))
    if out:
        _save(res, meta, out)
    return res, meta
