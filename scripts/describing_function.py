r"""Describing function of trained delayed-feedback controllers.

Drive a controller with X(t) = a cos(w t) (its delay taps then see a cos(w (t - tau_i))) and
take the first harmonic of u:
    N(a, w) = (2 / (a T)) \int_0^T u(t) e^{-i w t} dt ,   T = 2 pi / w.
For a linear law u = a0 X + sum a_i X(t - tau_i), N = k(iw) = a0 + sum a_i e^{-iw tau_i}
for every a. Saturation (u_max tanh) only shrinks |N| at large a. An amplitude
*gain schedule* shows up as an N(a, w0) whose phase or small-a magnitude changes with a.
Reference: the LQG compensator k_LQG(iw) (scripts/lqg_bound.py), optimal at small a.

    python scripts/describing_function.py --beta 0 --runs runs/trans_beta0 runs/linh2L_beta0 \
        runs/stat_beta0 --h2-json runs/h2_beta.json --out runs/describing_beta0.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from desync import controllers as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--beta", type=float, default=0.0, help="units of pi")
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--runs", nargs="*", default=[])
ap.add_argument("--h2-json", default=None)
ap.add_argument("--amps", type=float, nargs=3, default=[-3.0, 0.0, 37], help="log10 a_min, log10 a_max, n")
ap.add_argument("--omegas", type=float, nargs="*", default=[0.8, 0.9, 1.0, 1.1, 1.2])
ap.add_argument("--M", type=int, default=512, help="samples per period")
ap.add_argument("--out", required=True)
a = ap.parse_args()
T0, beta = 2 * math.pi, a.beta * math.pi
DT = torch.float64
amps = np.logspace(a.amps[0], a.amps[1], int(a.amps[2]))


def load_stat(d):
    ra = json.loads((Path(d) / "args.json").read_text())
    if ra.get("arch") == "gru":
        c = C.AdaptiveGRU(m=ra["m"], hidden=ra["gru_hidden"], tau_min=2 * ra["dt"], tau_max=2 * T0,
                          every=ra["gru_every"], dtype=DT)
        c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
        return c
    if ra.get("blend"):
        z = (0.0, [0.0] * ra["m"], [1.0] * ra["m"])
        c = C.BlendedLinear(z, z, tau_min=2 * ra["dt"], tau_max=2 * T0, dtype=DT)
        c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
        return (c, ra) if False else c
    c = C.NeuralDelay(m=ra["m"], hidden=tuple(h for h in ra["hidden"] if h > 0), tau_init=np.linspace(0.25, 1, ra["m"]) * T0,
                      tau_min=2 * ra["dt"], tau_max=2 * T0, u_max=2.0, dtype=DT)
    c.load_state_dict(torch.load(Path(d) / "ctrl.pt", map_location="cpu", weights_only=False))
    return c


def load_h2():
    L = [r for r in json.loads(Path(a.h2_json).read_text()) if r["kind"] == "linear4" and r.get("feasible", True)
         and abs(r["beta"] - beta) < 1e-6 and abs(r["lam"] - a.lam) < 1e-9][0]
    c = C.NeuralDelay(m=len(L["a"]), hidden=(), tau_min=0.04, tau_max=2 * T0, u_max=None, dtype=DT)
    c.mlp[-1].weight.data.zero_()
    c.init_linear(L["a0"], L["a"], L["taus"], mlp_scale=0.0)
    return c


@torch.no_grad()
def describing(c):
    tau = c.delays().double().numpy()
    out = np.zeros((len(a.omegas), len(amps)), complex)
    for i, w in enumerate(a.omegas):
        t = np.arange(a.M) * (2 * math.pi / w) / a.M
        ph = np.exp(-1j * w * t)
        for j, A in enumerate(amps):
            x_now = torch.tensor(A * np.cos(w * t))
            x_del = torch.tensor(A * np.cos(w * (t[:, None] - tau[None, :])))
            u = c(x_now, x_del, 0.0).double().numpy()
            out[i, j] = 2 * (u * ph).mean() / A
    # small-signal transfer function from the Jacobian at the origin (autograd), for a check
    x0 = torch.zeros(1, dtype=DT, requires_grad=True)
    xd0 = torch.zeros(1, len(tau), dtype=DT, requires_grad=True)
    with torch.enable_grad():
        u0 = c(x0, xd0, 0.0)
        g0, gd = torch.autograd.grad(u0.sum(), (x0, xd0))
    k_lin = [complex(g0.item() + (gd[0].numpy() * np.exp(-1j * w * tau)).sum()) for w in a.omegas]
    return out, k_lin, tau


import lqg_bound as Q  # noqa: E402

r = Q.lqg(a.lam, beta)
k_lqg = [complex(r["k_D"] + r["k_c"] / (1j * w - r["k_pole"])) for w in a.omegas]
res = dict(beta=a.beta, lam=a.lam, amps=amps.tolist(), omegas=a.omegas,
           k_lqg=[[z.real, z.imag] for z in k_lqg], controllers=[])
specs = [(Path(d).name, load_stat(d)) for d in a.runs]
if a.h2_json:
    specs.append(("H2-opt linear4", load_h2()))
iw0 = int(np.argmin(np.abs(np.array(a.omegas) - 1.0)))
print(f"beta = {a.beta} pi   k_LQG(i w0) = {abs(k_lqg[iw0]):.3f} at {np.degrees(np.angle(k_lqg[iw0])):+.0f} deg", file=sys.stderr)
for name, c in specs:
    Nf, k_lin, tau = describing(c)
    res["controllers"].append(dict(name=name, taus=tau.tolist(), N_re=Nf.real.tolist(), N_im=Nf.imag.tolist(),
                                   k_lin=[[z.real, z.imag] for z in k_lin]))
    row = Nf[iw0]
    pick = [0, len(amps) // 3, 2 * len(amps) // 3, len(amps) - 1]
    s = "  ".join(f"a={amps[j]:.3g}: {abs(row[j]):.2f}@{np.degrees(np.angle(row[j])):+.0f}" for j in pick)
    print(f"{name:20s} k_lin {abs(k_lin[iw0]):.2f}@{np.degrees(np.angle(k_lin[iw0])):+.0f}   {s}", file=sys.stderr)
Path(a.out).write_text(json.dumps(res))
print("wrote", a.out, file=sys.stderr)
