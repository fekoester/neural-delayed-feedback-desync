"""Paired comparison of transient areas A against a reference controller.

usage: python scripts/paired_transient.py runs/transient3_e_beta0.json [--ref trans_beta0]
Prints A, the paired relative gap 100*(A/A_ref - 1) with its paired standard error, and the
steady-state floor for every controller in the file. The bound A* = 1619 is printed as a gap too.
"""
import argparse, json
import numpy as np

A_STAR = 1619.1

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--ref", default=None, help="reference name (default: first trans_* entry)")
a = ap.parse_args()

for f in a.files:
    d = json.load(open(f))
    res = d["results"]
    ref = next(r for r in res if (r["name"] == a.ref if a.ref else r["name"].startswith("trans")))
    Ar = np.asarray(ref["A_traj"], float)
    print(f"\n{f}  beta = {d['beta']} pi, ref = {ref['name']}  (A* = {A_STAR})")
    print(f"{'controller':24s} {'A':>8s} {'vs A*':>8s} {'vs ref':>16s} {'floor J':>8s} {'t_hit':>6s}")
    for r in res:
        A = np.asarray(r["A_traj"], float)
        rel = 100 * (A.mean() / Ar.mean() - 1)
        # paired s.e. of the ratio via the delta method on per-start differences
        se = 100 * np.std(A - Ar * A.mean() / Ar.mean(), ddof=1) / np.sqrt(len(A)) / Ar.mean()
        print(f"{r['name']:24s} {r['A']:8.0f} {100*(r['A']/A_STAR-1):+7.1f}% "
              f"{rel:+7.2f} ± {se:4.2f}% {r['floor_J']:8.4f} {r['t_hit']:6.2f}")
