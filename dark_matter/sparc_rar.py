"""RAR from raw SPARC data vs the derived dT-form g = sqrt(gb^2 + 2*A*gb).
Cuts as in McGaugh+2016: Inc>30, Q<=2, e_Vobs/Vobs<0.1; Y_disk=0.5, Y_bul=0.7."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

K = 1e6 / 3.0857e19          # (km/s)^2/kpc -> m/s^2
CH0 = 7.10e-10               # c*H0 for H0=73 km/s/Mpc (SPARC convention)
HERE = Path(__file__).resolve().parent


def read_quality(path=None):
    path = HERE / "SPARC_Lelli2016c.mrt" if path is None else Path(path)
    qual = {}
    for ln in path.read_text(encoding="latin-1").splitlines():
        t = ln.split()
        if len(t) < 18:
            continue
        try:
            qual[t[0]] = (float(t[5]), int(t[17]))
        except ValueError:
            continue
    return qual


def read_points(path=None):
    path = HERE / "MassModels_Lelli2016c.mrt" if path is None else Path(path)
    rows = []
    for ln in path.read_text(encoding="latin-1").splitlines():
        t = ln.split()
        if len(t) != 10:
            continue
        try:
            rows.append((t[0],) + tuple(float(x) for x in t[1:]))
        except ValueError:
            continue
    return rows


def build_rar(qual, rows):
    out = {}
    for name, D, R, Vo, eVo, Vg, Vd, Vb, sbd, sbb in rows:
        inc, q = qual.get(name, (0, 9))
        if inc <= 30 or q > 2 or Vo <= 0 or eVo / Vo >= 0.1 or R <= 0:
            continue
        gbar = (Vg * abs(Vg) + 0.5 * Vd * abs(Vd) + 0.7 * Vb * Vb) * K / R
        if gbar <= 0:
            continue
        out.setdefault(name, []).append((gbar, Vo * Vo * K / R))
    return out


def fit_logA(gb, go, model, lo=-12.0, hi=-9.0):
    def loss(la):
        delta = np.log10(model(gb, 10 ** la)) - np.log10(go)
        return np.mean(delta ** 2)

    res = minimize_scalar(loss, bounds=(lo, hi), method="bounded")
    if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x):
        raise RuntimeError(f"scale fit failed: {res.message}")
    return res.x, np.sqrt(res.fun)


def dt_form(gb, A):
    return np.sqrt(gb ** 2 + 2 * A * gb)


def mcgaugh_form(gb, a0):
    return gb / -np.expm1(-np.sqrt(gb / a0))


def main():
    rar = build_rar(read_quality(), read_points())
    gb = np.concatenate([[p[0] for p in v] for v in rar.values()])
    go = np.concatenate([[p[1] for p in v] for v in rar.values()])
    print(f"galaxies={len(rar)}  points={len(gb)}")
    for label, model in (("dT-form ", dt_form), ("McGaugh ", mcgaugh_form)):
        la, rms = fit_logA(gb, go, model)
        print(f"{label}: best A={10**la:.3e} = cH0/{CH0/10**la:.2f}  "
              f"scatter={rms:.4f} dex")
    perA = [fit_logA(np.array([p[0] for p in v]), np.array([p[1] for p in v]),
                     dt_form)[0] for v in rar.values() if len(v) >= 6]
    lo, med, hi = np.percentile(perA, [16, 50, 84])
    print(f"per-galaxy A (dT, n={len(perA)}): median={10**med:.3e} "
          f"= cH0/{CH0/10**med:.2f}  spread(16-84)={ (hi-lo)/2:.3f} dex")


if __name__ == "__main__":
    main()
