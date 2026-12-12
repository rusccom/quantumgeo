"""Artifacts preserve failed numerical or physical gates without clipping."""
import hashlib
import json
import numpy as np

from ngc2403_gravity_response.inputs import SOURCE
from ngc2403_mode_check.config import OUTPUT, STRENGTH
from ngc2403_response_check.solver import amplitudes


def source_hash():
    return hashlib.sha256((SOURCE/"source_profiles.csv").read_bytes()).hexdigest()


def write_json(name, record):
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/name).write_text(json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")


def save_profiles(name, result):
    if "solved" not in result:
        return
    solved, field = result["solved"], result["linear_field"]
    settings = solved["settings"]
    radii = np.linspace(settings["inner_kpc"], settings["outer_kpc"], 4001)
    values = amplitudes(radii, solved)
    arrays = {key: values[key] for key in ("radius", "S", "U", "V", "W", "v0", "surface0")}
    arrays.update({"linear_"+key: field[key] for key in ("radius_kpc", "g0_kms2_kpc", "phi2_kms2", "dphi2_kms2_kpc")})
    arrays.update({"source_radius_kpc": result["workspace"]["source"]["radius_kpc"], "gas2": result["gas2"]})
    np.savez_compressed(OUTPUT/(name+".npz"), **arrays)


def summary_record(result, case):
    omitted = {"workspace", "solved", "linear_field", "gas2"}
    record = {key: value for key, value in result.items() if key not in omitted}
    return record | {"case": case, "source_sha256": source_hash(), "stellar_m2_strength": STRENGTH,
                     "spatial_convergence": "Not inherited from another boundary or pattern-speed case; separate comparisons required.",
                     "physical_scope": "Artificial weak linear control; no full-action nonlinear-fluid or observational-fit claim."}
