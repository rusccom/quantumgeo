"""Numerical homology and fixed-data likelihood checks for nuisance calculations."""
import os
import sys
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from gqumond_disk_check.action_field import disk_forces
from gqumond_disk_check.data_loader import GALAXIES
from gqumond_disk_check.disk_model import at_observations, build_model, combined_jet
from gqumond_disk_check.evaluation import model_data
from gqumond_disk_check.run import OUTPUT, save_json, solar_parameters


def validation_settings():
    return {"r_min": 1e-7, "r_max": 1000.0, "radial_count": 601,
            "max_degree": 128, "angular_count": 256, "height_factor": 1.0}


def scaled_data(data, distance, amplitude):
    result = deepcopy(data)
    for component in ("stars", "gas", "observations"):
        result[component]["radius_kpc"] *= distance
    result["stars"]["surface"] *= amplitude
    for key in ("hi_msun_pc2", "h2_msun_pc2", "surface"):
        result["gas"][key] *= amplitude
    result["star_height_kpc"] *= distance
    result["gas_height_kpc"] *= distance
    result["metadata"]["distance_mpc"] *= distance
    return result


def discrepancy(actual, expected):
    difference = np.asarray(actual) - np.asarray(expected)
    absolute = float(np.max(np.abs(difference)))
    peak = float(np.max(np.abs(expected)))
    return {"max_absolute": absolute, "relative_to_expected_peak": absolute / max(peak, 1e-100),
            "rms_absolute": float(np.sqrt(np.mean(difference ** 2))),
            "all_finite": bool(np.isfinite(actual).all() and np.isfinite(expected).all())}


def jet_checks(base, direct, scale):
    distance, amplitude = scale
    result = {}
    for key, values in base.items():
        factor = amplitude if key.startswith("p_") else amplitude / distance
        result[key] = discrepancy(direct[key], factor * values)
    return result


def component_checks(base, direct, scale):
    distance, amplitude = scale
    result = {}
    for name in ("stars", "gas"):
        original, changed = base[name], direct[name]
        result[name] = {"jet": jet_checks(original["jet"], changed["jet"], scale),
                        "force": discrepancy(changed["force"], amplitude * original["force"]),
                        "mass": discrepancy(changed["mass_solar"],
                                            amplitude * distance ** 2 * original["mass_solar"])}
    return result


def force_curves(model, radius, parameters):
    forces = disk_forces(model["radius"], combined_jet(model, 0.5), model["angular"], parameters)
    return {"qumond": at_observations(model, forces["qumond"], radius),
            "gqumond": at_observations(model, forces["qumond"] + forces["delta"], radius)}


def curve_check(base, direct, data, scale, parameters):
    distance, amplitude = scale
    radius = data["observations"]["radius_kpc"]
    effective = parameters | {"a0": parameters["a0"] / amplitude,
                               "ell": parameters["ell"] / distance}
    nominal = force_curves(base, radius, effective)
    actual = force_curves(direct, radius * distance, parameters)
    expected = {key: np.sqrt(distance * amplitude) * value for key, value in nominal.items()}
    unscaled = force_curves(base, radius, parameters | {"a0": effective["a0"]})
    wrong = np.sqrt(distance * amplitude) * unscaled["gqumond"]
    return {"ell_kpc": parameters["ell"], "effective_ell_kpc": effective["ell"],
            "effective_a0": effective["a0"], "velocity_units": "km/s",
            "qumond": discrepancy(actual["qumond"], expected["qumond"]),
            "gqumond": discrepancy(actual["gqumond"], expected["gqumond"]),
            "if_ell_not_rescaled": discrepancy(actual["gqumond"], wrong)}


def case_record(data, base, scale, settings, parameters):
    distance, amplitude = scale
    changed = scaled_data(data, distance, amplitude)
    grid = settings | {key: settings[key] * distance for key in ("r_min", "r_max")}
    direct = build_model(changed, grid)
    curves = [curve_check(base, direct, data, scale, parameters | {"ell": ell})
              for ell in (0.0001, 0.05)]
    return {"distance_ratio": distance, "surface_amplitude": amplitude,
            "newtonian": component_checks(base, direct, scale), "rotation_curves": curves}


def projected_likelihood_check(data):
    observed = data["observations"]
    initial = data["metadata"]["inclination_deg"]
    s0 = np.sin(np.deg2rad(initial))
    velocity = observed["velocity_kms"] * np.linspace(0.95, 1.1, len(observed["radius_kpc"]))
    result = []
    for angle in (initial - 6, initial + 6):
        sine = np.sin(np.deg2rad(angle))
        projected = (velocity * sine - observed["velocity_kms"] * s0) / (observed["error_kms"] * s0)
        deprojected = (velocity - observed["velocity_kms"] * s0 / sine) / (observed["error_kms"] * s0 / sine)
        result.append({"inclination_deg": angle, "residual_identity": discrepancy(projected, deprojected),
                       "chi2_projected": float(projected @ projected),
                       "chi2_deprojected": float(deprojected @ deprojected)})
    return result


def galaxy_validation(name, settings, parameters):
    data = model_data(name)
    base = build_model(data, settings)
    scales = ((0.8, 1.0), (1.2, 1.0), (0.8, 1.3), (1.2, 0.7))
    return {"name": name, "cases": [case_record(data, base, value, settings, parameters) for value in scales],
            "projected_likelihood": projected_likelihood_check(data)}


def run_validation():
    settings, parameters = validation_settings(), solar_parameters()
    return {"settings": settings, "parameters": parameters,
            "scope": "Numerical identities at a deliberately modest spatial resolution, not absolute convergence or a galaxy fit.",
            "diagnostic_length": "ell=0.05 kpc deliberately magnifies Hessian terms to reveal an omitted ell/D rescaling; it is not the fitted screening length.",
            "height_convention": "All vertical heights and radial lengths scale linearly with distance.",
            "inclination_identity": "Uses deterministic perturbed model speeds only to compare two algebraically identical residual conventions; no observational fit is made.",
            "galaxies": [galaxy_validation(name, settings, parameters) for name in GALAXIES]}


def main():
    result = run_validation()
    destination = OUTPUT / "nuisance_scaling_validation.json"
    save_json(destination, result)
    print(destination)


if __name__ == "__main__":
    main()
