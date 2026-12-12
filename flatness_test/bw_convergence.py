"""Bisognano-Wichmann convergence test for the lattice modular Hamiltonian.
Single-particle EH: h = ln((1-C)/C). Predictions: critical -- parabolic
Cardy-Tonni profile, height ~ l; massive relativistic -- same near-edge slope
(BW universality); non-relativistic gap -- slope breaks (needs P-rel)."""
import numpy as np

from qwz1d import corr_kernel_1d, region_corr_1d


def modular_single_particle(C, clip=1e-14):
    nu, V = np.linalg.eigh(C)
    nu = np.clip(nu.real, clip, 1 - clip)
    return (V * np.log((1 - nu) / nu)) @ V.conj().T


def block_norms(h, ell, r):
    """Frobenius norms of orbital 2x2 blocks coupling sites (i, i+r)."""
    out = []
    for i in range(ell - r):
        blk = h[np.ix_([i, ell + i], [i + r, ell + i + r])]
        out.append(np.linalg.norm(blk))
    return np.array(out)


def edge_slope(b, npts=6):
    """Pair-averaged near-edge slope of the coupling profile (kills staggering)."""
    npts = min(npts, len(b) // 2)
    if npts < 2:
        raise ValueError("at least four coupling values are required")
    x = np.arange(len(b), dtype=float) + 1.0
    xs = (x[0:2 * npts:2] + x[1:2 * npts:2]) / 2
    bs = (b[0:2 * npts:2] + b[1:2 * npts:2]) / 2
    return float(np.polyfit(xs, bs, 1)[0])


def parabola_deviation(b):
    """Max relative deviation of the profile from the CFT parabola 4x(1-x)."""
    x = (np.arange(len(b)) + 1.0) / (len(b) + 1.0)
    ref = 4 * x * (1 - x)
    scale = b.max()
    if not np.isfinite(scale) or scale <= 0:
        raise FloatingPointError("coupling profile has no positive finite scale")
    prof = b / scale
    sm = (prof[:-1] + prof[1:]) / 2
    rm = (ref[:-1] + ref[1:]) / 2
    return float(np.max(np.abs(sm - rm)))


def locality_ratio(h, ell, rmax=6):
    nn = np.sum(block_norms(h, ell, 1) ** 2)
    far = sum(np.sum(block_norms(h, ell, r) ** 2) for r in range(2, rmax + 1))
    if not np.isfinite(nn) or not np.isfinite(far) or nn <= 0 or far < 0:
        raise FloatingPointError("invalid coupling norms in locality ratio")
    return float(np.sqrt(far / nn))


def scan_model(L, m, ells):
    kern = corr_kernel_1d(L, m, max(ells))
    rows = []
    for ell in ells:
        h = modular_single_particle(region_corr_1d(kern, ell))
        b = block_norms(h, ell, 1)
        rows.append((ell, edge_slope(b), b.max(), parabola_deviation(b),
                     locality_ratio(h, ell)))
    return rows


def report(L, m, ells, label):
    print(f"m={m} ({label})")
    rows = scan_model(L, m, ells)
    for ell, sl, bmax, dev, loc in rows:
        print(f"  l={ell:3d}  edge slope={sl:7.4f}  height={bmax:8.3f}  "
              f"parabola dev={dev:.3f}  nonlocal/NN={loc:.4f}")
    ls = [r[0] for r in rows]
    hfit = np.polyfit(np.log(ls), np.log([r[2] for r in rows]), 1)[0]
    print(f"  height ~ l^{hfit:.3f}")


if __name__ == "__main__":
    ells = (8, 12, 16, 20, 24, 28)
    report(4096, 1.0, ells, "critical Dirac, v=1: expect parabola, height~l")
    report(4096, 1.2, ells, "massive relativistic, xi~5: expect same edge slope")
    report(4096, 3.0, ells, "non-relativistic lattice gap: expect slope breaks")
