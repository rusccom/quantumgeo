"""Reproducible numerical artifacts; invalid responses remain explicitly marked."""
import json
import numpy as np

from ngc2403_response_check.config import OUTPUT
from ngc2403_response_check.solver import amplitudes


def write_json(name, value):
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def save_solution(name, solved):
    if not solved["success"]:
        return
    settings = solved["settings"]
    radius = np.linspace(settings["inner_kpc"], settings["outer_kpc"], 4001)
    values = amplitudes(radius, solved)
    columns = {"radius_physical_kpc": radius, "equilibrium_velocity_kms": values["v0"], "surface0_hi_he_msun_pc2": values["surface0"]}
    for key in ("U", "V", "S", "W"):
        columns[key+"_real"], columns[key+"_imag"] = values[key].real, values[key].imag
    np.savetxt(OUTPUT/(name+".csv"), np.column_stack(list(columns.values())), delimiter=",", header=",".join(columns), comments="")


def save_field(name, field):
    keys = ("radius_kpc", "g0_kms2_kpc", "phi0_kms2", "phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc")
    np.savez_compressed(OUTPUT/(name+".npz"), **{key: field[key] for key in keys})


def boundary_comparison(first, second):
    if not first["success"] or not second["success"]:
        return {"available": False}
    radius = np.linspace(2., 4.5, 1001)
    a, b = amplitudes(radius, first), amplitudes(radius, second)
    return {"available": True, "domain_kpc": [2., 4.5],
            "max_radial_amplitude_change_kms": float(np.max(abs(a["U"]-b["U"]))),
            "max_tangential_amplitude_change_kms": float(np.max(abs(a["V"]-b["V"]))),
            "max_density_amplitude_change": float(np.max(abs(a["S"]-b["S"]))),
            "scope": "Differences of complex response amplitudes; not observed LOS velocities and not uncertainty intervals."}
