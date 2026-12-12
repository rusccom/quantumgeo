"""Resolution and independently specified geometry variations at fixed fitted M/L."""
import json
import numpy as np

from gqumond_disk_check.data_loader import DATA
from gqumond_disk_check.disk_model import build_model
from gqumond_disk_check.evaluation import predict


def default_settings():
    return {"r_min": 1e-7, "r_max": 1000.0, "radial_count": 1601,
            "max_degree": 512, "angular_count": 1024, "height_factor": 1.0}


def evaluated_variant(data, parameters, mass_to_light, specification):
    label, changes = specification
    settings = default_settings() | changes
    model = build_model(data, settings)
    result = predict(model, data, parameters, mass_to_light)
    return {"label": label, "settings": settings,
            "qumond_km_s": result["qumond_km_s"], "delta_km_s": result["delta_km_s"],
            "screened_statistics": result["screened_statistics"],
            "gas_mass_solar": model["gas"]["mass_solar"]}


def resolution_scan(data, parameters, mass_to_light):
    variants = [("coarse", {"radial_count": 1001, "max_degree": 256, "angular_count": 512}),
                ("fine", {"radial_count": 2401, "max_degree": 1024, "angular_count": 1536}),
                ("radial", {"radial_count": 3201}),
                ("domain", {"r_min": 1e-8, "r_max": 2000, "radial_count": 1921})]
    return [evaluated_variant(data, parameters, mass_to_light, variant) for variant in variants]


def geometry_scan(data, parameters, mass_to_light):
    audits = json.loads((DATA / "map_reduction.json").read_text(encoding="utf-8"))
    audit = next(row for row in audits if row["name"] == data["metadata"]["name"])
    factor = audit["sparc_hi_mass_msun"] / audit["total_hi_mass_msun"]
    variants = [("half_height", {"height_factor": 0.5, "max_degree": 1024, "angular_count": 1536}),
                ("double_height", {"height_factor": 2.0}),
                ("long_gas_tail", {"gas_tail_factor": 0.5}),
                ("short_gas_tail", {"gas_tail_factor": 2.0}),
                ("sparc_hi_normalization", {"hi_factor": factor})]
    return [evaluated_variant(data, parameters, mass_to_light, variant) for variant in variants]


def comparison_summary(result):
    fit = result["fit"]
    sigma = result["observations"]["error_kms"]
    fine = next(row for row in result["convergence"] if row["label"] == "fine")
    return {"max_screening_change_mm_s": float(np.max(np.abs(fit["delta_km_s"])) * 1e6),
            "max_change_over_observed_sigma": float(np.max(np.abs(fit["delta_km_s"]) / sigma)),
            "fine_grid_baseline_change_km_s": float(np.max(np.abs(fine["qumond_km_s"] - fit["qumond_km_s"]))),
            "fine_grid_correction_change_mm_s": float(np.max(np.abs(fine["delta_km_s"] - fit["delta_km_s"])) * 1e6),
            "max_geometry_velocity_change_km_s": max(float(np.max(np.abs(row["qumond_km_s"] - fit["qumond_km_s"]))) for row in result["sensitivity"]),
            "max_screening_in_geometry_scan_mm_s": max(float(np.max(np.abs(row["delta_km_s"]))) * 1e6 for row in result["sensitivity"])}
