"""Fixed-error projected velocities and catalogue-informed nuisance penalties."""
import json
from pathlib import Path
import numpy as np

from gqumond_disk_check.action_field import disk_forces, qumond_force
from gqumond_disk_check.disk_model import at_observations
from gqumond_disk_check.nuisance_bank import evaluated_jet

SOURCE = json.loads((Path(__file__).parent / "data/nuisance_sources.json").read_text(encoding="utf-8"))
A0_UNIT = 3085.677581491367


def physical_parameters(block, name, scenario):
    source = SOURCE["galaxies"][name]
    ml = 0.5 * 10 ** (0.1 * block[0])
    distance = source["distance_mpc"] + source["distance_sigma_mpc"] * block[1]
    inclination = source["inclination_deg"] + source["inclination_sigma_deg"] * block[2]
    hi = (1 + 0.05 * block[3]) * scenario.get("hi_centers", {}).get(name, 1.0)
    return {"ml": ml, "distance": distance, "d": distance / source["distance_mpc"],
            "inclination": inclination, "hi": hi, "molecule": scenario.get("molecule", 1.0)}


def predicted_curve(scale, block, bank, options):
    parameters = physical_parameters(block, bank["data"]["metadata"]["name"], options)
    values = [parameters[key] for key in ("inclination", "ml", "hi", "molecule")]
    jet = evaluated_jet(bank, values, options.get("direct", False))
    action = {"a0": scale * A0_UNIT, "ell": 0.0001 / parameters["d"]}
    if options.get("screened", False):
        force = disk_forces(bank["radius"], jet, bank["angular"], action)
        force = force["qumond"] + force["delta"]
    else:
        force = qumond_force(bank["radius"], jet, bank["angular"], action["a0"])
    velocity = at_observations(bank, force, bank["data"]["observations"]["radius_kpc"])
    original = bank["data"]["metadata"]["inclination_deg"]
    projection = np.sin(np.deg2rad(parameters["inclination"])) / np.sin(np.deg2rad(original))
    return velocity * np.sqrt(parameters["d"]) * projection


def data_residual(scale, block, bank, options):
    observed = bank["data"]["observations"]
    velocity = predicted_curve(scale, block, bank, options)
    return (velocity - observed["velocity_kms"]) / observed["error_kms"]


def residuals(values, banks, options):
    blocks = np.asarray(values[1:]).reshape(3, 4)
    data = [data_residual(values[0], block, bank, options) for block, bank in zip(blocks, banks)]
    return np.r_[np.concatenate(data), values[1:]]
