"""Project the unchanged final GQUMOND disk onto observed sky positions."""
import json
from pathlib import Path

import numpy as np

from gqumond_kinematics_check.ring_geometry import disk_coordinates

ROOT = Path(__file__).parents[1]


def galaxy_fit(scenario="final"):
    saved = json.loads((ROOT / "gqumond_disk_check/results/nuisance_fit.json").read_text())
    return next(row for row in saved[scenario]["galaxies"] if row["name"] == "NGC2403")


def projected_theory(sky, geometry, scenario="final"):
    fit = galaxy_fit(scenario)
    source = fit["observations"]
    changed = geometry | {"inclination_deg": fit["parameters"]["inclination"]}
    coordinates = disk_coordinates(sky, changed)
    radius = coordinates["radius"] * 3.16e3 / 206264.80624709636
    nominal = np.interp(radius, source["radius_kpc"], fit["velocity_nominal_projection_km_s"],
                        left=np.nan, right=np.nan)
    velocity = geometry["systemic_kms"] + nominal * np.sin(np.deg2rad(63)) * np.cos(coordinates["theta"])
    velocity[~np.isfinite(sky["velocity"])] = np.nan
    return sky | {"velocity": velocity, "estimator": "final GQUMOND sky projection", "model_geometry": changed}
