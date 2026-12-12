"""Main RAR analysis: global model fits and per-galaxy dT universality."""
import numpy as np

from sparc import build_rar, stacked, CH0
from forms import carnot_form, dt_form, fit_logA, mcgaugh_form, t_form


def per_galaxy_A(rar, min_pts=6):
    out = []
    for v in rar.values():
        if len(v) < min_pts:
            continue
        gb = np.array([p[0] for p in v])
        go = np.array([p[1] for p in v])
        out.append(fit_logA(gb, go, dt_form)[0])
    return np.array(out)


def compute():
    rar = build_rar()
    gb, go = stacked(rar)
    res = {"n_gal": len(rar), "n_pts": len(gb)}
    models = (("dt", dt_form), ("t", t_form), ("mcgaugh", mcgaugh_form),
              ("carnot", carnot_form))
    for key, model in models:
        la, rms = fit_logA(gb, go, model)
        res[f"A_{key}"], res[f"rms_{key}"] = 10 ** la, rms
    perA = per_galaxy_A(rar)
    lo, med, hi = np.percentile(perA, [16, 50, 84])
    res["A_pergal_med"], res["A_pergal_spread"] = 10 ** med, (hi - lo) / 2
    return res


def main():
    r = compute()
    print(f"galaxies={r['n_gal']}  points={r['n_pts']}")
    for key in ("mcgaugh", "dt", "t", "carnot"):
        print(f"{key:8}: A={r[f'A_{key}']:.3e} = cH0/{CH0 / r[f'A_{key}']:.2f}"
              f"  scatter={r[f'rms_{key}']:.4f} dex")
    print(f"per-galaxy dT: median A=cH0/{CH0 / r['A_pergal_med']:.2f}"
          f"  spread(16-84)={r['A_pergal_spread']:.3f} dex")
    return r


if __name__ == "__main__":
    main()
