"""Bounded-prior and alternative-HI diagnostics for the three-galaxy pilot."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from gqumond_disk_check.data_loader import GALAXIES
from gqumond_disk_check.evaluation import model_data
from gqumond_disk_check.nuisance_bank import make_grid
from gqumond_disk_check.nuisance_likelihood import SOURCE
from gqumond_disk_check.nuisance_optimizer import optimize
from gqumond_disk_check.nuisance_run import build_banks, evaluated_result, initial_values
from gqumond_disk_check.run import OUTPUT, save_json
from gqumond_disk_check.scans import default_settings


def specifications():
    centers = {name: SOURCE["galaxies"][name]["sparc_mass_to_local_map_mass"] for name in GALAXIES}
    return [("nuisance_three_sigma", {"pull_bound": 3.0}),
            ("nuisance_hi_catalogue", {"hi_centers": centers})]


def comparison(first, second):
    result = []
    for before, after in zip(first["galaxies"], second["galaxies"]):
        delta = after["velocity_nominal_projection_km_s"] - before["velocity_nominal_projection_km_s"]
        error = before["observations"]["error_kms"]
        result.append({"name": before["name"], "max_velocity_change_km_s": float(np.max(np.abs(delta))),
                       "max_velocity_change_over_sigma": float(np.max(np.abs(delta) / error)),
                       "data_chi2_change": after["data_chi2"] - before["data_chi2"]})
    return result


def coarse_result(banks, specification):
    name, options = specification
    initial = initial_values()
    if "pull_bound" in options:
        initial[1:] = np.clip(initial[1:], -2.9, 2.9)
    fit = optimize(banks, initial, options)
    direct = evaluated_result(fit, banks, options | {"screened": True, "direct": True})
    interpolated = evaluated_result(fit, banks, options | {"screened": True})
    result = {"name": name, "options": options, "optimizer": fit, "coarse_direct": direct,
              "coarse_interpolated": interpolated,
              "interpolation_comparison": comparison(interpolated, direct),
              "scope": "Conditional penalized optimum for a stated nuisance scenario; no posterior interval or evidence calculation."}
    save_json(OUTPUT / (name + ".json"), result)
    return result


def coarse_calculations():
    settings = default_settings() | {"radial_count": 1001, "max_degree": 256, "angular_count": 512}
    banks = build_banks(settings)
    results = [coarse_result(banks, item) for item in specifications()]
    return results, settings


def direct_contexts(settings):
    radius, angular = make_grid(settings)
    return [{"data": model_data(name), "settings": settings, "radius": radius, "angular": angular}
            for name in GALAXIES]


def fine_evaluation(result, coarse_settings):
    settings = default_settings()
    banks = direct_contexts(settings)
    options = result["options"] | {"screened": True, "direct": True}
    fine = evaluated_result(result["optimizer"], banks, options)
    changes = comparison(result["coarse_direct"], fine)
    result.update({"coarse_settings": coarse_settings, "fine_settings": settings,
                   "fine_direct": fine, "grid_comparison": changes,
                   "fine_grid_tolerance_over_sigma": 0.1,
                   "fine_grid_within_tolerance": all(row["max_velocity_change_over_sigma"] < 0.1 for row in changes)})
    save_json(OUTPUT / (result["name"] + ".json"), result)
    print({"name": result["name"], "fine_data_chi2": fine["data_chi2"], "prior_chi2": fine["prior_chi2"],
           "fine_grid_within_tolerance": result["fine_grid_within_tolerance"],
           "active_bounds": result["optimizer"]["active_bounds"].tolist()}, flush=True)


def local_fit(result, spacing):
    previous = result.get("refined", result)
    evaluated = previous["fine_direct"]
    centers = [row["parameters"]["inclination"] for row in evaluated["galaxies"]]
    banks = build_banks(result["coarse_settings"], centers, spacing)
    initial = np.asarray(previous["optimizer"]["values"])
    fit = optimize(banks, initial, result["options"])
    options = result["options"] | {"screened": True}
    direct = evaluated_result(fit, banks, options | {"direct": True})
    interpolated = evaluated_result(fit, banks, options)
    return {"optimizer": fit, "inclination_spacing_deg": spacing, "coarse_direct": direct,
            "coarse_interpolated": interpolated, "bank_angles": [bank["angles"] for bank in banks],
            "interpolation_comparison": comparison(interpolated, direct)}


def refine_result(result, spacing):
    refined = local_fit(result, spacing)
    fine_banks = direct_contexts(default_settings())
    options = result["options"] | {"screened": True, "direct": True}
    fine = evaluated_result(refined["optimizer"], fine_banks, options)
    refined.update({"fine_direct": fine, "grid_comparison": comparison(refined["coarse_direct"], fine)})
    result.setdefault("refinement_history", []).append(refined)
    result["refined"] = refined
    save_json(OUTPUT / (result["name"] + ".json"), result)
    print({"name": result["name"], "spacing_deg": spacing, "fine_data_chi2": fine["data_chi2"],
           "prior_chi2": fine["prior_chi2"], "interpolation": refined["interpolation_comparison"],
           "active_bounds": refined["optimizer"]["active_bounds"].tolist()}, flush=True)


def refine_saved():
    for name, _ in specifications():
        result = json.loads((OUTPUT / (name + ".json")).read_text(encoding="utf-8"))
        for spacing in (0.375, 0.375, 0.125):
            if refinement_complete(result):
                break
            refine_result(result, spacing)
        result["refinement_complete"] = refinement_complete(result)
        save_json(OUTPUT / (name + ".json"), result)


def refinement_complete(result):
    if "refined" not in result:
        return False
    rows = result["refined"]["interpolation_comparison"] + result["refined"]["grid_comparison"]
    return all(row["max_velocity_change_over_sigma"] < 0.1 for row in rows)


def main():
    results, settings = coarse_calculations()
    for result in results:
        fine_evaluation(result, settings)
    refine_saved()


if __name__ == "__main__":
    refine_saved() if "--refine" in sys.argv else main()
