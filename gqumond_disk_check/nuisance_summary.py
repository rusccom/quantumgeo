"""Collect verified final nuisance scenarios without rerunning their optimizers."""
import json
from pathlib import Path

from gqumond_disk_check.run import OUTPUT, save_json


def load_result(name):
    return json.loads((OUTPUT / (name + ".json")).read_text(encoding="utf-8"))


def compact_fit(fit):
    return {"a0_m_s2": fit["values"][0] * 1e-10, "data_chi2": fit["data_chi2"],
            "prior_chi2": fit["prior_chi2"], "optimizer_success": fit["success"],
            "galaxies": [{key: galaxy[key] for key in ("name", "parameters", "prior_pulls", "data_chi2")}
                         for galaxy in fit["galaxies"]]}


def assembled_results(main):
    catalogue = load_result("nuisance_hi_catalogue")
    bounded = load_result("nuisance_three_sigma")
    if not catalogue["refinement_complete"] or not bounded["refinement_complete"]:
        raise ValueError("Alternative fits need verified inclination and spatial refinement")
    main["alternative_hi_catalogue"] = catalogue["refined"]["fine_direct"]
    main["bounded_nuisance"] = bounded["refined"]["fine_direct"]
    keys = ("baseline", "final", "bounded_nuisance", "alternative_hi_catalogue")
    return {key: compact_fit(main[key]) for key in keys}


def main():
    result = load_result("nuisance_fit")
    summary = assembled_results(result)
    numerics = load_result("nuisance_numerics")
    scope = Path(__file__).parent / "data/nuisance_scope.json"
    summary.update({"scope": json.loads(scope.read_text(encoding="utf-8")), "solar": result["solar"],
                    "grid_change": numerics["grid_change"], "screening_change": numerics["screening_change"],
                    "interpolation_check": result["interpolation_check"],
                    "additional_results": ["nuisance_gas_sensitivity.json", "nuisance_scaling_validation.json",
                                           "nuisance_profile_audit.json", "kuzmin_qumond_validation.json"]})
    result["scope"] = summary["scope"]
    save_json(OUTPUT / "nuisance_fit.json", result)
    save_json(OUTPUT / "nuisance_summary.json", summary)
    print(json.dumps({key: value["data_chi2"] for key, value in summary.items() if "data_chi2" in value}))


if __name__ == "__main__":
    main()
