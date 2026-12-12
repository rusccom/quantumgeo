"""Spatial convergence and the screened-action correction at the final fit."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gqumond_disk_check.nuisance_alternatives import comparison, direct_contexts
from gqumond_disk_check.nuisance_run import evaluated_result
from gqumond_disk_check.run import OUTPUT, save_json
from gqumond_disk_check.scans import default_settings


def evaluate_final(reference, settings):
    banks = direct_contexts(settings)
    screened = evaluated_result(reference, banks, {"screened": True, "direct": True})
    qumond = evaluated_result(reference, banks, {"direct": True})
    return {"screened": screened, "qumond": qumond,
            "grid_change": comparison(reference, screened),
            "screening_change": comparison(qumond, screened)}


def main():
    saved = json.loads((OUTPUT / "nuisance_fit.json").read_text(encoding="utf-8"))
    fine = default_settings() | {"radial_count": 2401, "max_degree": 1024, "angular_count": 1536}
    result = evaluate_final(saved["final"], fine)
    result.update({"nominal_settings": default_settings(), "fine_settings": fine,
                   "scope": "Fixed fitted parameters; direct inclination profiles and exact GQUMOND field. No reoptimization.",
                   "tolerance_over_observational_sigma": 0.1})
    result["within_tolerance"] = all(row["max_velocity_change_over_sigma"] < 0.1 for row in result["grid_change"])
    save_json(OUTPUT / "nuisance_numerics.json", result)
    print(json.dumps({key: result[key] for key in ("grid_change", "screening_change", "within_tolerance")}), flush=True)


if __name__ == "__main__":
    main()
