"""Portable result records and public solutions for independent forward projection."""
import csv
import json

import numpy as np

from ngc2403_bisymmetric_check.inputs import OUTPUT
from ngc2403_bisymmetric_check.model import harmonic_profiles


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(name, value):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(value, indent=2, default=serializable), encoding="utf-8")


def write_csv(name, rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_profiles(solutions, context):
    rows = []
    for label, solution in solutions.items():
        radius = np.linspace(solution["radial_knots"][3], solution["radial_knots"][-4], 501)
        profile = harmonic_profiles(radius, solution, context)
        rows.extend({"cap_kms": float(label), "phase_deg": solution["phase_deg"],
                     **{key: value[index] for key, value in profile.items()}} for index in range(len(radius)))
    write_csv("profiles.csv", rows)


def write_predictions(predictions, context):
    rows = [{"index": int(context["indices"][index]), "radius_nominal_kpc": context["radius"][index],
             "theta_rad": context["theta"][index], "sector_weight": context["weight"][index],
             "observed_gaussian_kms": context["observed"][index],
             **{label + "_kms": values[index] for label, values in predictions.items()}}
            for index in range(len(context["radius"]))]
    write_csv("predictions.csv", rows)


def compact_summary(result, beam):
    rows = []
    for label, point in result["point"]["metrics"].items():
        rows.append({"model": label, "point_rms_kms": point["weighted_rms_kms"],
                     "point_to_beam_gaussian_rms_kms": beam["point_solution_forward"]["evaluations"][label]["metrics"]["weighted_rms_kms"],
                     "centroid_refit_to_beam_gaussian_rms_kms": beam["centroid_refit_forward"]["evaluations"][label]["metrics"]["weighted_rms_kms"],
                     "point_heldout_rms_kms": result["blocked_cv"]["aggregate_heldout_weighted_rms_kms"][label],
                     "centroid_heldout_rms_kms": beam["centroid_blocked_cv"]["aggregate_heldout_weighted_rms_kms"][label]})
    return {"sample_count": result["sample_count"], "models": rows, "quadrature": beam["quadrature"],
            "heldout_definition": result["blocked_cv"]["definition"],
            "min_train_test_beam_fwhm": min(fold["min_train_test_beam_fwhm"] for fold in result["blocked_cv"]["folds"]),
            "aligned_example": result["sensitivity"]["aligned_example"],
            "conclusion": "Small bounded bisymmetric velocities partially absorb the fixed circular discrepancy, including after the shared beam/Gaussian operator. All caps retained; larger caps improve training more than heldout prediction. Residuals and degeneracy remain, so this does not identify gravity or establish a physical noncircular gas response.",
            "limits": "Fixed mass, distance, geometry and brightness reconstruction; one intrinsic line width; no potential-response/continuity solution, likelihood, uncertainty interval, global theory exclusion or full-cube validation."}
