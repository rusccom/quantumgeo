"""Refine the inclination interpolation and evaluate direct-action best fits."""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from gqumond_disk_check.joint_fit import updated_solar
from gqumond_disk_check.nuisance_optimizer import optimize
from gqumond_disk_check.nuisance_run import build_banks, evaluated_result, inclination_centers
from gqumond_disk_check.run import OUTPUT, save_json
from gqumond_disk_check.scans import default_settings


def interpolation_checks(reference, interpolation):
    checks = []
    for direct, approximate in zip(reference["galaxies"], interpolation["galaxies"]):
        difference = np.array(direct["velocity_nominal_projection_km_s"]) - approximate["velocity_nominal_projection_km_s"]
        checks.append({"name": direct["name"], "max_velocity_difference_km_s": float(np.max(np.abs(difference))),
                       "max_difference_over_sigma": float(np.max(np.abs(difference) / direct["observations"]["error_kms"]))})
    return {"galaxies": checks, "data_chi2_difference": reference["data_chi2"] - interpolation["data_chi2"]}


def main():
    path = OUTPUT / "nuisance_fit.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    banks = build_banks(default_settings(), inclination_centers(result["nominal"]), 0.3)
    fit = optimize(banks, np.array(result["nominal"]["values"]), {})
    result["final"] = evaluated_result(fit, banks, {"screened": True, "direct": True})
    interpolation = evaluated_result(fit, banks, {"screened": True})
    result["interpolation_check"] = interpolation_checks(result["final"], interpolation)
    result["solar"] = updated_solar(fit["values"][0])
    save_json(path, result)
    print(json.dumps(result["interpolation_check"]), flush=True)


if __name__ == "__main__":
    main()
