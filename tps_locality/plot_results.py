"""Rebuild the two-panel figure from results/*.npz checkpoints."""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FLOOR = 1e-16


def clip(values):
    return np.maximum(values, FLOOR)


def load(pattern):
    out = {}
    for f in glob.glob(os.path.join(RESULTS, pattern)):
        with np.load(f) as data:
            out[os.path.basename(f)[:-4]] = {
                name: data[name].copy() for name in data.files}
    return out


def left_series(data):
    ns = sorted({int(v["n"]) for v in data.values()})
    gue, rnd, inf = [], [], []
    for n in ns:
        g = [float(v["rel"]) for k, v in data.items()
             if int(v["n"]) == n and "_gue_" in k]
        gue.append(np.median(g) if g else np.nan)
        rnd.append(next((float(v["rel"]) for k, v in data.items()
                         if int(v["n"]) == n and k.endswith("chain_rand")), np.nan))
        inf.append(next((float(v["rel"]) for k, v in data.items()
                         if int(v["n"]) == n and k.endswith("chain_informed")), np.nan))
    return ns, gue, rnd, inf


def plot_left(ax, data):
    ns, gue, rnd, inf = left_series(data)
    ax.semilogy(ns, clip(gue), "o-", c="tab:red", label="GUE spectra (median of samples)")
    ax.semilogy(ns, clip(rnd), "s--", c="tab:blue", label="chain spectra, random init")
    ax.semilogy(ns, clip(inf), "^:", c="tab:green", label="chain spectra, informed init")
    ax.axvline(6, color="gray", ls=":", lw=1)
    ax.text(6.05, 1e-12, "parameter-count\ncrossover n=6", fontsize=8, color="gray")
    ax.set_xlabel("n qubits")
    ax.set_ylabel("relative spectral residual")
    ax.set_title("Best found NN-chain fits (12n−9 params)")
    ax.legend(fontsize=8)


def lam_series(data, n):
    rows = sorted((v for v in data.values() if int(v["n"]) == n),
                  key=lambda v: float(v["lam"]))
    lam = np.array([float(v["lam"]) for v in rows])
    rel = np.array([float(v["rel"]) for v in rows])
    pld = np.array([float(v["per_level_over_delta"]) for v in rows])
    return lam, rel, pld


def plot_right(ax, data):
    info = []
    for n, c in ((7, "tab:purple"), (8, "tab:orange")):
        lam, rel, pld = lam_series(data, n)
        if len(lam) == 0:
            continue
        m = lam > 0
        ax.loglog(lam[m], np.maximum(rel[m], FLOOR), "o-", c=c,
                  label=f"n={n} (12n−9={12 * n - 9} par vs {2 ** n - 1} dof)")
        info.append(f"n={n}: rel={rel[0]:.0e} at λ=0, {pld[-1]:.2f}Δ/level at λ=1")
    ax.set_xlabel("λ  (target: spec[(1−λ)H_chain + λ·GUE])")
    ax.set_ylabel("residual (warm-start continuation)")
    ax.set_title("Exploratory continuation residuals")
    ax.legend(fontsize=8, loc="lower right")
    ax.text(0.02, 0.97, "\n".join(info), transform=ax.transAxes,
            va="top", fontsize=8)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_left(axes[0], load("left_*.npz"))
    plot_right(axes[1], load("lam_*.npz"))
    fig.tight_layout()
    out = os.path.join(RESULTS, "tps_locality.png")
    fig.savefig(out, dpi=150)
    print("figure ->", out)


if __name__ == "__main__":
    main()
