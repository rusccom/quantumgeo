"""Continue the disk pilot with catalogue errors and geometry re-deprojection."""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from gqumond_disk_check.data_loader import GALAXIES
from gqumond_disk_check.evaluation import model_data
from gqumond_disk_check.nuisance_bank import build_bank, default_angles
from gqumond_disk_check.nuisance_likelihood import SOURCE, data_residual, physical_parameters, predicted_curve
from gqumond_disk_check.nuisance_optimizer import optimize
from gqumond_disk_check.run import OUTPUT, save_json
from gqumond_disk_check.scans import default_settings


def initial_values():
    old = json.loads((OUTPUT / "joint_fit.json").read_text(encoding="utf-8"))
    values = [old["parameters"]["a0_m_s2"] / 1e-10]
    for galaxy in old["galaxies"]:
        values.extend([np.log10(galaxy["fit"]["mass_to_light"] / 0.5) / 0.1, 0, 0, 0])
    return np.array(values)


def build_banks(settings, centers=None, spacing=0.75):
    banks = []
    for index, name in enumerate(GALAXIES):
        print("Building inclination fields: " + name, flush=True)
        data = model_data(name)
        angles = None if centers is None else np.clip(centers[index] + np.arange(-4, 5) * spacing, 15, 87)
        if angles is not None:
            angles = np.unique(np.r_[default_angles(data), angles])
        banks.append(build_bank(data, settings, None if angles is None else np.unique(angles)))
    return banks


def evaluated_result(fit, banks, options):
    values = np.asarray(fit["values"])
    galaxies = []
    for index, bank in enumerate(banks):
        block = values[1 + 4 * index:5 + 4 * index]
        galaxies.append(galaxy_result(values[0], block, bank, options))
    return fit | {"galaxies": galaxies, "data_chi2": sum(g["data_chi2"] for g in galaxies),
                  "prior_chi2": float(np.sum(values[1:] ** 2)), "evaluation_options": options}


def galaxy_result(scale, block, bank, options):
    data = bank["data"]
    velocity = predicted_curve(scale, block, bank, options)
    residual = velocity - data["observations"]["velocity_kms"]
    return {"name": data["metadata"]["name"], "parameters": physical_parameters(block, data["metadata"]["name"], options),
            "prior_pulls": block, "data_chi2": float(np.sum((residual / data["observations"]["error_kms"]) ** 2)),
            "rms_projected_to_nominal_km_s": float(np.sqrt(np.mean(residual ** 2))),
            "velocity_nominal_projection_km_s": velocity, "observations": data["observations"]}


def inclination_centers(result):
    return [galaxy["parameters"]["inclination"] for galaxy in result["galaxies"]]


def main():
    coarse = default_settings() | {"radial_count": 1001, "max_degree": 256, "angular_count": 512}
    banks = build_banks(coarse)
    baseline = optimize(banks, initial_values(), {}, [0, 1, 5, 9])
    broad = optimize(banks, baseline["values"], {})
    result = {"baseline": evaluated_result(baseline, banks, {"screened": True, "direct": True}),
              "coarse": evaluated_result(broad, banks, {"screened": True, "direct": True})}
    save_json(OUTPUT / "nuisance_fit.json", result)
    centers = inclination_centers(result["coarse"])
    del banks
    banks = build_banks(default_settings(), centers)
    nominal = optimize(banks, broad["values"], {})
    result["nominal"] = evaluated_result(nominal, banks, {"screened": True, "direct": True})
    result["nominal_interpolated"] = evaluated_result(nominal, banks, {"screened": True})
    save_json(OUTPUT / "nuisance_fit.json", result)
    print(json.dumps({"chi2_data": result["nominal"]["data_chi2"], "chi2_prior": result["nominal"]["prior_chi2"]}), flush=True)


if __name__ == "__main__":
    main()
