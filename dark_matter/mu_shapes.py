"""Compare two phenomenological forms against the smooth empirical RAR fit
(McGaugh-Lelli-Schombert 2016): g_obs = g_bar/(1-exp(-sqrt(g_bar/a0))), a0=1.2e-10.
This is not a fit to observations; use dm_paper/code/run_rar.py for that.
Scheme T:  g^2/sqrt(g^2+A^2) = g_bar.
Scheme dT: g = sqrt(g_bar^2 + 2*A*g_bar)  (closed form)."""
import numpy as np
from scipy.optimize import minimize_scalar

A0_EMP = 1.2e-10
CH0 = 6.8e-10  # c*H0 for H0 = 70 km/s/Mpc, m/s^2
GBAR = np.logspace(-12, -8, 200)


def g_empirical(gbar):
    return gbar / -np.expm1(-np.sqrt(gbar / A0_EMP))


def g_scheme_T(gbar, A):
    x = np.asarray(gbar, dtype=float) / A
    y = np.sqrt(x) * np.sqrt(0.5 * (x + np.hypot(x, 2.0)))
    return A * y


def g_scheme_dT(gbar, A):
    return np.sqrt(gbar ** 2 + 2 * A * gbar)


def fit_scheme(g_fn):
    emp = np.log10(g_empirical(GBAR))

    def loss(logA):
        return np.mean((np.log10(g_fn(GBAR, 10 ** logA)) - emp) ** 2)

    res = minimize_scalar(loss, bounds=(-11, -9), method="bounded")
    if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x):
        raise RuntimeError(f"shape fit failed: {res.message}")
    A = 10 ** res.x
    dev = np.log10(g_fn(GBAR, A)) - emp
    return A, np.sqrt(np.mean(dev ** 2)), np.max(np.abs(dev))


def main():
    for name, fn in (("T  (mu=a/sqrt(a^2+A^2))", g_scheme_T),
                     ("dT (mu=(sqrt(a^2+A^2)-A)/a)", g_scheme_dT)):
        A, rms, mx = fit_scheme(fn)
        print(f"scheme {name}:")
        print(f"   best A = {A:.3e} m/s^2 = cH0/{CH0 / A:.2f}"
              f"   rms dev = {rms:.4f} dex   max dev = {mx:.4f} dex")


if __name__ == "__main__":
    main()
