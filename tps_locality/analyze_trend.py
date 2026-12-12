"""Explore local-search upper bounds in units of the mean level spacing."""
import glob
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def gue_points():
    out = {}
    for filename in glob.glob(str(RESULTS / "left_n*_gue_s*.npz")):
        with np.load(filename) as data:
            out.setdefault(int(data["n"]), []).append(float(data["rel"]))
    return dict(sorted(out.items()))


def per_level_over_delta(rel, n):
    d = 2 ** n
    delta = 4.0 / (np.sqrt(d) * (d - 1))   # semicircle range 4/sqrt(d) for norm-1 spectrum
    return (rel / np.sqrt(d)) / delta


def main():
    print("Exploratory local-search upper bounds; no global minimum is certified.")
    ns, ratio = [], []
    for n, rels in gue_points().items():
        r = per_level_over_delta(np.median(rels), n)
        ns.append(n), ratio.append(r)
        print(f"n={n}: median rel={np.median(rels):.3e}  per-level error = {r:.3f} Delta")
    m = [i for i, n in enumerate(ns) if n >= 7]
    beta = np.polyfit([ns[i] for i in m], np.log2([ratio[i] for i in m]), 1)[0]
    print(f"exploratory fit n>=7: per-level/Delta ~ 2^({beta:.3f}*n)")
    c = np.mean([ratio[i] / 2 ** (0.5 * ns[i]) for i in m])
    n_cross = 2 * np.log2(1.0 / c)
    print(f"if sqrt(d) is imposed: c={c:.4f}; extrapolated crossing n~{n_cross:.1f}")


if __name__ == "__main__":
    main()
