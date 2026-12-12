"""Multiprecision BW test past the double-precision wall (XX chain, exact kernel).
C_ij = sin(pi(i-j)/2)/(pi(i-j)), i=j: 1/2 -- infinite-line critical chain.
Predictions: NN profile t_i = pi*x(l-x)/l (top pi*l/4), shape 4x(1-x),
long-range tails subleading, eps-ladder density ln(l)/pi^2."""
import numpy as np
from mpmath import mp, mpf, pi, sin, log, matrix, eigsy

mp.dps = 60


def xx_corr(ell):
    C = matrix(ell, ell)
    for i in range(ell):
        C[i, i] = mpf(1) / 2
        for j in range(i + 1, ell):
            d = i - j
            C[i, j] = C[j, i] = sin(pi * d / 2) / (pi * d)
    return C


def modular_mp(C):
    nu, V = eigsy(C)
    eps = [log((1 - v) / v) for v in nu]
    ell = C.rows
    h = matrix(ell, ell)
    for i in range(ell):
        for j in range(i, ell):
            s = sum(V[i, k] * eps[k] * V[j, k] for k in range(ell))
            h[i, j] = h[j, i] = s
    return h, [float(e) for e in eps]


def couplings(h, r):
    ell = h.rows
    return np.array([abs(float(h[i, i + r])) for i in range(ell - r)])


def ladder_slope(eps):
    e = np.sort(np.array([x for x in eps if x > 0]))
    k = np.arange(1, len(e) + 1) - 0.5
    return float(np.polyfit(k, e, 1)[0])


def analyze(ell):
    h, eps = modular_mp(xx_corr(ell))
    b = couplings(h, 1)
    x = (np.arange(len(b)) + 1.0) / (len(b) + 1.0)
    dev = float(np.max(np.abs(b / b.max() - 4 * x * (1 - x))))
    far = sum(np.sum(couplings(h, r) ** 2) for r in (2, 3, 4, 5))
    loc = float(np.sqrt(far / np.sum(b ** 2)))
    return b.max(), dev, loc, ladder_slope(eps)


def main():
    rows = []
    for ell in (8, 12, 16, 24, 32, 40):
        top, dev, loc, a = analyze(ell)
        rows.append((ell, top, dev, loc, a))
        print(f"l={ell:3d}  top={top:8.3f}  top/(pi*l/4)={top / (np.pi * ell / 4):.4f}"
              f"  shape dev={dev:.4f}  tails/NN={loc:.4f}  1/ladder={1 / a:.4f}")
    ls = np.array([r[0] for r in rows], float)
    print(f"top ~ l^{np.polyfit(np.log(ls), np.log([r[1] for r in rows]), 1)[0]:.4f}"
          f"  (BW/CFT predicts 1.0)")
    c = np.polyfit(np.log(ls), [1 / r[4] for r in rows], 1)[0]
    print(f"ladder: 1/slope = {c:.4f}*ln(l)+...  coef*pi^2 = {c * np.pi ** 2:.4f}"
          f"  (predict 1.0)")


if __name__ == "__main__":
    main()
