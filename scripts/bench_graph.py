#!/usr/bin/env python
"""Benchmark + check the graph-captured TBPTT segment against eager execution.

    python scripts/bench_graph.py --bank data/full/bank_kuramoto.pt --B 32 --N 10000 --steps 250

Prints: capture time, ms/step eager vs graph (fwd+bwd), relative loss/grad
differences between graph replay and eager, peak memory.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desync import controllers as C, datasets as ds  # noqa: E402
from desync.graphed import SegmentRollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--N", type=int, default=None, help="subsample oscillators (default all)")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    dev, DT = torch.device("cuda"), torch.float32
    bank = torch.load(a.bank, weights_only=False)
    if a.N and a.N < bank["state"].shape[1]:
        key = ds.PER_OSC[bank["name"]]
        bank = dict(bank, N=a.N, state=bank["state"][:, :a.N], **{key: bank[key][:, :a.N]})
    sysm, info, x, Xh, _ = ds.load_bank(bank, idx=torch.arange(a.B), device=dev, dtype=DT)
    dt = info["dt"]
    period = info.get("period") or 6.283185307179586
    tau_max = 2 * period
    torch.manual_seed(0)
    ctrl = C.NeuralDelay(m=4, hidden=(64, 64), tau_init=[p * period for p in (0.25, 0.5, 0.75, 1.0)],
                         tau_min=2 * dt, tau_max=tau_max, u_max=2.0, dtype=DT).to(dev)
    with torch.no_grad():
        ctrl.lin.normal_(0, 0.3)
    Lh = SegmentRollout.hist_len(tau_max, dt)
    H = Xh[:, -Lh:].contiguous()
    pn = ("omega", "K", "beta")
    params = tuple(getattr(sysm, n).contiguous() for n in pn)
    W = torch.full((a.steps,), 1.0 / a.steps, device=dev)
    nsc = torch.zeros(a.B, 1, device=dev)
    seg = SegmentRollout(sysm, ctrl, dt, a.steps, Lh, pn)
    print(f"B={a.B} N={sysm.N} steps={a.steps} history={Lh}  {torch.cuda.get_device_name(0)}")

    def run(fn):
        ctrl.zero_grad(set_to_none=True)
        xT, HT, R2, u2, _ = fn(x, H, W, nsc, *params)
        L = (R2 + 0.1 * u2).mean()
        L.backward()
        return L.detach().clone(), {n: p.grad.detach().clone() for n, p in ctrl.named_parameters()}, xT.clone()

    # eager
    run(seg); torch.cuda.synchronize()
    t = time.time()
    for _ in range(a.reps):
        Le, ge, xe = run(seg)
    torch.cuda.synchronize()
    te = (time.time() - t) / a.reps
    print(f"eager : {1e3 * te / a.steps:7.3f} ms/step (fwd+bwd)  {te:.2f} s/segment", flush=True)

    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    g = torch.cuda.make_graphed_callables(seg, (x, H, W, nsc, *params))
    torch.cuda.synchronize()
    print(f"capture: {time.time() - t:.1f} s, peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    run(g); torch.cuda.synchronize()
    t = time.time()
    for _ in range(a.reps):
        Lg, gg, xg = run(g)
    torch.cuda.synchronize()
    tg = (time.time() - t) / a.reps
    print(f"graph : {1e3 * tg / a.steps:7.3f} ms/step (fwd+bwd)  {tg:.2f} s/segment   speed-up {te / tg:.1f}x")
    rel = lambda u, v: float((u - v).norm() / v.norm().clamp_min(1e-30))
    print(f"loss eager {Le.item():.6e} graph {Lg.item():.6e}  rel diff {rel(Lg, Le):.1e}")
    print("grad rel diff: " + ", ".join(f"{n} {rel(gg[n], ge[n]):.1e}" for n in ge))
    print(f"state rel diff {rel(xg, xe):.1e}")


if __name__ == "__main__":
    main()
