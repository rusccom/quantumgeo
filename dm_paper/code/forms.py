"""Interpolation forms and log-space fitting.

T:       mu = g/sqrt(g^2+A^2)                         [deep square-root law]
dT:      g_obs = sqrt(g_bar^2 + 2*A*g_bar)            [deep square-root law]
McGaugh: g_obs = g_bar / (1 - exp(-sqrt(g_bar/a0)))   [empirical M16 form]
Carnot:  mu = 1 - A/sqrt(g^2+A^2)                    [deep cube-root law]
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

BRENT_XTOL = np.nextafter(0.0, 1.0)
BRENT_RTOL = 4 * np.finfo(float).eps


def dt_form(gb, A):
    return np.sqrt(gb ** 2 + 2 * A * gb)


def t_form(gb, A):
    """Full-temperature accounting, evaluated through y=g_obs/A."""
    x = np.asarray(gb, dtype=float) / A
    y = np.sqrt(x) * np.sqrt(0.5 * (x + np.hypot(x, 2.0)))
    return A * y


def mcgaugh_form(gb, a0):
    return gb / -np.expm1(-np.sqrt(gb / a0))


def carnot_point(gb, A):
    """Solve the Carnot balance in y=g_obs/A, avoiding dimensional xtol."""
    if not np.isfinite(gb) or not np.isfinite(A) or gb < 0 or A <= 0:
        raise ValueError("Carnot inputs require finite gb >= 0 and A > 0")
    x = float(gb / A)
    if x == 0.0:
        return 0.0

    def balance(y):
        root = np.hypot(y, 1.0)
        return y * (y / root) * (y / (root + 1.0)) - x

    y = brentq(balance, x, x + 1.0, xtol=BRENT_XTOL, rtol=BRENT_RTOL)
    return A * y


def carnot_form(gb, A):
    return np.array([carnot_point(x, A) for x in np.atleast_1d(gb)])


def fit_logA(gb, go, model, lo=-12.0, hi=-9.0):
    """Least-squares in log10 g_obs; returns (log10 A_best, rms scatter in dex)."""
    gb, go = np.asarray(gb, dtype=float), np.asarray(go, dtype=float)
    if gb.size == 0 or gb.shape != go.shape:
        raise ValueError("gb and go must have the same non-empty shape")
    if not np.all(np.isfinite(gb)) or not np.all(np.isfinite(go)):
        raise ValueError("gb and go must be finite")
    if np.any(gb <= 0) or np.any(go <= 0):
        raise ValueError("gb and go must be positive")
    logo = np.log10(go)

    def loss(la):
        return np.mean((np.log10(model(gb, 10 ** la)) - logo) ** 2)

    res = minimize_scalar(loss, bounds=(lo, hi), method="bounded")
    if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x):
        raise RuntimeError(f"scale fit failed: {res.message}")
    return res.x, float(np.sqrt(res.fun))
