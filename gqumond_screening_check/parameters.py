"""Inputs reused from the previous Solar-system and QUMOND calculations."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qumond_efe_check.quadrupole import newtonian_external
from solar_system_check.inputs import calibrate, load_orbits


def load_parameters():
    orbits = load_orbits()
    calibration = calibrate()
    source = ROOT / "qumond_efe_check/data/sources.json"
    sources = json.loads(source.read_text(encoding="utf-8"))
    a0 = float(calibration["full_t"]["scale_m_s2"])
    ge = sources["external_field"]["mean_m_s2"]
    gm = orbits["solar_gm_m3_s2"]
    parsec = orbits["au_m"] * 648000 / 3.141592653589793
    vertical = 2 * 3.141592653589793 * gm * 47 / parsec ** 2
    return {"a0_m_s2": a0, "g_external_m_s2": ge, "solar_gm_m3_s2": gm,
            "r_mond_m": (gm / a0) ** 0.5, "au_m": orbits["au_m"],
            "parsec_m": parsec,
            "eN": float(newtonian_external(ge / a0)), "calibration": calibration,
            "eN_disk_approx": float(newtonian_external(ge / a0, vertical / a0)),
            "cassini": sources["cassini"]["park2026"],
            "physical_external_range_m_s2": sources["external_field"]["primary_range_m_s2"]}
