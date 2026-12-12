"""Explore power fits to continuation upper bounds from lambda scans."""
import glob
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def series(n):
    rows = []
    pattern = str(RESULTS / f"lam_n{n}_i*.npz")
    for filename in sorted(glob.glob(pattern)):
        with np.load(filename) as data:
            rows.append((float(data["lam"]), float(data["rel"]),
                         float(data["per_level_over_delta"])))
    rows.sort()
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
            np.array([r[2] for r in rows]))


def report(n):
    lam, rel, pld = series(n)
    m = (lam > 0) & (lam <= 0.02)
    alpha, logc = np.polyfit(np.log(lam[m]), np.log(rel[m]), 1)
    plateau = rel[lam >= 0.25].mean()
    print(f"n={n}: exploratory alpha={alpha:.4f}  c={np.exp(logc):.4f}  "
          f"mean rel(lam>=.25)={plateau:.3e}  at lam=1: {pld[-1]:.3f} Delta")
    for L, r in zip(lam[lam > 0][:6], rel[lam > 0][:6]):
        print(f"   lam={L:<6g} rel={r:.3e}  rel/lam={r / L:.4f}")


if __name__ == "__main__":
    print("Local continuation gives upper bounds, not certified global minima.")
    for n in (7, 8):
        report(n)
