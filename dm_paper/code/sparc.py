"""SPARC data loading and RAR construction (cuts as in McGaugh et al. 2016)."""
import os
from pathlib import Path

import numpy as np

DATA = Path(os.getenv("SPARC_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
K = 1e6 / 3.0857e19          # (km/s)^2/kpc -> m/s^2
CH0 = 7.10e-10               # c*H0 for H0 = 73 km/s/Mpc (SPARC convention)
OMEGA_L = 0.7


def read_quality():
    qual = {}
    path = DATA / "SPARC_Lelli2016c.mrt"
    for ln in path.read_text(encoding="latin-1").splitlines():
        t = ln.split()
        if len(t) < 18:
            continue
        try:
            qual[t[0]] = (float(t[5]), int(t[17]))
        except ValueError:
            continue
    return qual


def read_points():
    rows = []
    path = DATA / "MassModels_Lelli2016c.mrt"
    for ln in path.read_text(encoding="latin-1").splitlines():
        t = ln.split()
        if len(t) != 10:
            continue
        try:
            rows.append((t[0],) + tuple(float(x) for x in t[1:]))
        except ValueError:
            continue
    return rows


def build_rar(y_disk=0.5, y_bul=0.7):
    """Quality cuts: Inc>30 deg, Q<=2, e_V/V<0.1. Returns {galaxy: [(gbar, gobs)]}."""
    qual, out = read_quality(), {}
    for name, D, R, Vo, eVo, Vg, Vd, Vb, _, _ in read_points():
        inc, q = qual.get(name, (0, 9))
        if inc <= 30 or q > 2 or Vo <= 0 or eVo / Vo >= 0.1 or R <= 0:
            continue
        gbar = (Vg * abs(Vg) + y_disk * Vd * abs(Vd) + y_bul * Vb * Vb) * K / R
        if gbar > 0:
            out.setdefault(name, []).append((gbar, Vo * Vo * K / R))
    return out


def stacked(rar):
    gb = np.concatenate([[p[0] for p in v] for v in rar.values()])
    go = np.concatenate([[p[1] for p in v] for v in rar.values()])
    return gb, go
