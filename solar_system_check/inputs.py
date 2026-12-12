"""Observed orbital inputs and the existing SPARC calibration."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"


def load_orbits():
    data = json.loads((DATA / "orbits.json").read_text(encoding="utf-8"))
    for planet in data["planets"]:
        planet["a_m"] = planet["a_au"] * data["au_m"]
        planet["gm"] = data["solar_gm_m3_s2"]
    return data


def calibrate():
    sys.path.insert(0, str(ROOT / "dm_paper" / "code"))
    from forms import dt_form, fit_logA, t_form
    from sparc import build_rar, stacked

    rar = build_rar()
    gb, go = stacked(rar)
    result = {"n_galaxies": len(rar), "n_points": len(gb)}
    for name, model in (("dt", dt_form), ("full_t", t_form)):
        log_scale, rms = fit_logA(gb, go, model)
        result[name] = {"scale_m_s2": 10 ** log_scale, "rar_rms_dex": rms}
    return result


def input_hashes():
    tables = (ROOT / "dm_paper" / "data").glob("*.mrt")
    files = list(DATA.glob("*.json")) + list(tables)
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}
