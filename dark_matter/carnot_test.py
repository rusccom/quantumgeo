"""Exponent discrimination: Carnot-efficiency accounting mu = 1 - Tc/Tloc
gives a deep-regime CUBE-root law g ~ (2A^2 gbar)^(1/3); the dT accounting
gives the sqrt law. Fit both to raw SPARC and compare scatter."""
import numpy as np
from scipy.optimize import brentq

from sparc_rar import read_quality, read_points, build_rar, fit_logA, dt_form, CH0


def carnot_point(gb, A):
    """Solve in y=g/A so root tolerances are dimensionless."""
    if not np.isfinite(gb) or not np.isfinite(A) or gb < 0 or A <= 0:
        raise ValueError("Carnot inputs require finite gb >= 0 and A > 0")
    x = float(gb / A)
    if x == 0.0:
        return 0.0

    def balance(y):
        root = np.hypot(y, 1.0)
        return y * (y / root) * (y / (root + 1.0)) - x

    y = brentq(balance, x, x + 1, xtol=np.nextafter(0.0, 1.0),
               rtol=4 * np.finfo(float).eps)
    return A * y


def carnot_form(gb, A):
    return np.array([carnot_point(x, A) for x in gb])


def main():
    rar = build_rar(read_quality(), read_points())
    gb = np.concatenate([[p[0] for p in v] for v in rar.values()])
    go = np.concatenate([[p[1] for p in v] for v in rar.values()])
    for label, model in (("dT (sqrt law)   ", dt_form),
                         ("Carnot (cube law)", carnot_form)):
        la, rms = fit_logA(gb, go, model)
        print(f"{label}: best A={10**la:.3e} = cH0/{CH0/10**la:.2f}  "
              f"scatter={rms:.4f} dex")


if __name__ == "__main__":
    main()
