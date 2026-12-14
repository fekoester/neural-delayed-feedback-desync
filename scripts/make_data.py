#!/usr/bin/env python
"""Generate datasets.  python scripts/make_data.py --scale small [--only kuramoto_bank ...]
--scale small : CPU smoke-test sizes (minutes).   --scale full : GPU sizes."""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desync import datasets as ds  # noqa: E402
from desync import presets  # noqa: E402

SCALES = {
    "small": dict(B_bank=16, N=1000, N_small=500, T_trans=600.0, sweep_n=(11, 13),
                  sweep_T=300.0, chart_n=(61, 61), sysid_T=300.0),
    "full": dict(B_bank=256, N=10000, N_small=2000, T_trans=2000.0, sweep_n=(41, 49),
                 sweep_T=1000.0, chart_n=(161, 161), sysid_T=2000.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="small", choices=SCALES)
    ap.add_argument("--out", default="data")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dtype", default=None, choices=["float32", "float64"],
                    help="default: float64 on cpu, float32 on cuda/rocm")
    a = ap.parse_args()
    S, out, dev = SCALES[a.scale], Path(a.out) / a.scale, a.device
    dt_name = a.dtype or ("float64" if dev == "cpu" else "float32")
    DT = getattr(torch, dt_name)
    print(f"device={dev} dtype={dt_name} torch={torch.__version__}", flush=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    kp = presets.PRESETS["kuramoto"]
    T0 = 2 * math.pi / kp["w0"]
    gains = np.linspace(-1.0, 1.0, S["sweep_n"][0])
    taus = np.linspace(0.1 * T0, 1.5 * T0, S["sweep_n"][1])

    jobs = {
        "oa_bank": lambda: ds.sync_bank("ott_antonsen", S["B_bank"], T_trans=S["T_trans"],
                                        device=dev, dtype=DT, out=out / "bank_ott_antonsen.pt"),
        "kuramoto_bank": lambda: ds.sync_bank("kuramoto", S["B_bank"], S["N"], T_trans=S["T_trans"],
                                              device=dev, dtype=DT, out=out / "bank_kuramoto.pt"),
        "kuramoto_noisy_bank": lambda: ds.sync_bank("kuramoto", S["B_bank"], S["N"],
                                                    T_trans=S["T_trans"], device=dev, dtype=DT, D=0.01,
                                                    quantiles=False,
                                                    out=out / "bank_kuramoto_noisy.pt"),
        "sl_bank": lambda: ds.sync_bank("stuart_landau", S["B_bank"] // 2, S["N_small"],
                                        T_trans=S["T_trans"], device=dev, dtype=DT,
                                        out=out / "bank_stuart_landau.pt"),
        "bvdp_bank": lambda: ds.sync_bank("bvdp", S["B_bank"] // 2, S["N_small"],
                                          T_trans=max(S["T_trans"], 1000.0), device=dev, dtype=DT,
                                          out=out / "bank_bvdp.pt"),
        "hr_bank": lambda: ds.sync_bank("hindmarsh_rose", S["B_bank"] // 2, S["N_small"],
                                        T_trans=max(S["T_trans"], 2000.0), device=dev, dtype=DT,
                                        out=out / "bank_hindmarsh_rose.pt"),
        "kuramoto_free": lambda: ds.free_traces("kuramoto", 4, S["N"], T=1000.0, device=dev, dtype=DT,
                                                out=out / "free_kuramoto.pt"),
        "bvdp_free": lambda: ds.free_traces("bvdp", 4, S["N_small"], T=2000.0, device=dev, dtype=DT,
                                            out=out / "free_bvdp.pt"),
        "hr_free": lambda: ds.free_traces("hindmarsh_rose", 4, S["N_small"], T=2000.0,
                                          device=dev, dtype=DT, out=out / "free_hindmarsh_rose.pt"),
        "kuramoto_sysid": lambda: ds.sysid(out / "bank_kuramoto.pt", T=S["sysid_T"], device=dev, dtype=DT,
                                           out=out / "sysid_kuramoto.pt"),
        "oa_chart_pyragas": lambda: ds.oa_chart("pyragas", np.linspace(-1, 1, S["chart_n"][0]),
                                                np.linspace(0.05, 2 * T0, S["chart_n"][1]),
                                                K=kp["K"], Delta=kp["Delta"], w0=kp["w0"],
                                                out=out / "oa_chart_pyragas.pt"),
        "oa_chart_rp": lambda: ds.oa_chart("rp", np.linspace(-1, 1, S["chart_n"][0]),
                                           np.linspace(0.05, 2 * T0, S["chart_n"][1]),
                                           K=kp["K"], Delta=kp["Delta"], w0=kp["w0"],
                                           out=out / "oa_chart_rp.pt"),
        "oa_sweep_pyragas": lambda: ds.baseline_sweep(out / "bank_ott_antonsen.pt", "pyragas",
                                                      gains, taus, T=S["sweep_T"],
                                                      t_skip=S["sweep_T"] / 2, device=dev, dtype=DT,
                                                      out=out / "sweep_oa_pyragas.pt"),
        "kuramoto_sweep_pyragas": lambda: ds.baseline_sweep(out / "bank_kuramoto.pt", "pyragas",
                                                            gains, taus, T=S["sweep_T"],
                                                            t_skip=S["sweep_T"] / 2, device=dev, dtype=DT,
                                                            out=out / "sweep_kuramoto_pyragas.pt"),
        "kuramoto_sweep_pht": lambda: ds.baseline_sweep(out / "bank_kuramoto.pt", "pht_quarter",
                                                        np.linspace(0, 4, S["sweep_n"][0]), taus,
                                                        T=S["sweep_T"], t_skip=S["sweep_T"] / 2,
                                                        device=dev, dtype=DT,
                                                        out=out / "sweep_kuramoto_pht.pt"),
    }
    for name, job in jobs.items():
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        _, meta = job()
        keep = {k: v for k, v in meta.items() if k not in ("info",)}
        print(f"[{time.time() - t0:7.1f}s] {name}: {keep}", flush=True)


if __name__ == "__main__":
    main()
