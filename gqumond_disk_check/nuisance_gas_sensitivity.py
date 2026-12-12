"""Direct gas-shape sensitivities at fixed fitted parameters; no refits."""
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from gqumond_disk_check.data_loader import GALAXIES
from gqumond_disk_check.evaluation import model_data
from gqumond_disk_check.nuisance_bank import make_grid
from gqumond_disk_check.nuisance_likelihood import physical_parameters, predicted_curve
from gqumond_disk_check.run import OUTPUT, save_json
from gqumond_disk_check.scans import default_settings

H2_MASS_MSUN = 1.9456925e7
H2_SCALE_KPC = 1.87625


def compact_profile_mass(radius, surface):
    left, right = radius[:-1], radius[1:]
    integral = (right - left) * ((2 * left + right) * surface[:-1]
                                + (left + 2 * right) * surface[1:]) / 6
    core = 0.5 * radius[0]**2 * surface[0]
    return 2 * np.pi * 1e6 * (core + np.sum(integral))


def added_co_profile(data):
    radius = data["gas"]["radius_kpc"]
    surface = np.exp(-radius / H2_SCALE_KPC)
    surface *= H2_MASS_MSUN / compact_profile_mass(radius, surface)
    return surface


def modified_data(data, variant):
    changed = deepcopy(data)
    if variant["label"] == "published_integrated_h2_exponential":
        changed["gas"]["h2_msun_pc2"] = added_co_profile(changed)
    elif "h2_factor" in variant:
        changed["gas"]["h2_msun_pc2"] *= variant["h2_factor"]
    gas = changed["gas"]
    gas["sigma_msun_pc2"] = gas["hi_msun_pc2"] + gas["h2_msun_pc2"]
    gas["surface"] = gas["sigma_msun_pc2"].copy()
    return changed


def variants(name):
    cases = [{"label": "long_gas_tail", "gas_tail_factor": 0.5},
             {"label": "short_gas_tail", "gas_tail_factor": 2.0}]
    if name == "NGC2403":
        cases.append({"label": "published_integrated_h2_exponential", "h2_mass_msun": H2_MASS_MSUN,
                      "exponential_scale_kpc": H2_SCALE_KPC, "mass_already_includes_helium": True})
    if name == "NGC3198":
        cases.extend([{"label": "positive_h2_input_xco_075", "h2_factor": 0.75},
                      {"label": "positive_h2_input_xco_200", "h2_factor": 2.0}])
    return cases


def curve_record(velocity, observations, baseline):
    residual = velocity - observations["velocity_kms"]
    difference = velocity - baseline
    return {"velocity_nominal_projection_km_s": velocity,
            "data_chi2": float(np.sum((residual / observations["error_kms"])**2)),
            "rms_residual_km_s": float(np.sqrt(np.mean(residual**2))),
            "maximum_curve_change_km_s": float(np.max(np.abs(difference))),
            "rms_curve_change_km_s": float(np.sqrt(np.mean(difference**2))),
            "maximum_curve_change_over_observed_sigma": float(np.max(np.abs(difference) / observations["error_kms"]))}


def direct_curve(bank, fixed, variant):
    modified = bank | {"data": modified_data(bank["data"], variant),
                       "settings": bank["settings"] | {"gas_tail_factor": variant.get("gas_tail_factor", 1.)}}
    scale, block, options = fixed
    return predicted_curve(scale, block, modified, options)


def variant_record(bank, fixed, baseline, variant):
    velocity = direct_curve(bank, fixed, variant)
    observations = bank["data"]["observations"]
    result = curve_record(velocity, observations, baseline)
    base = curve_record(baseline, observations, baseline)
    return variant | result | {"delta_data_chi2": result["data_chi2"] - base["data_chi2"]}


def galaxy_record(data, context, fixed):
    settings, grid = context
    name = data["metadata"]["name"]
    bank = {"data": data, "settings": settings, "radius": grid[0], "angular": grid[1]}
    baseline = direct_curve(bank, fixed, {"label": "reference"})
    cases = [variant_record(bank, fixed, baseline, variant) for variant in variants(name)]
    scale, block, options = fixed
    print(json.dumps({"name": name, "cases": [{"label": c["label"], "max_change_km_s": c["maximum_curve_change_km_s"]} for c in cases]}), flush=True)
    return {"name": name, "parameters": physical_parameters(block, name, options),
            "observations": data["observations"], "a0_m_s2": scale * 1e-10,
            "reference": curve_record(baseline, data["observations"], baseline), "variants": cases}


def run(result):
    selected = "final" if "final" in result else "nominal"
    fit = result[selected]
    values = np.asarray(fit["values"])
    settings = default_settings()
    grid = make_grid(settings)
    options = fit.get("evaluation_options", {}) | {"screened": True, "direct": True, "molecule": 1.0}
    galaxies = [galaxy_record(model_data(name), (settings, grid),
                             (values[0], values[1 + 4 * index:5 + 4 * index], options))
                for index, name in enumerate(GALAXIES)]
    audit = {"reference_fit": selected, "fixed_fit_values": values, "settings": settings,
             "galaxies": galaxies, "scope": "Direct GQUMOND gas-shape sensitivity at fixed fitted a0, ell, D, i, M/L and HI factor; no refits and no confidence intervals",
             "molecular_convention": "XCO rescales positive observed H2 input nodes before reprojection and total-gas log interpolation; never rescales the signed difference of total and HI interpolants",
             "ngc2403_h2_convention": "Exponential CO shape sampled on nominal gas radii, flat unresolved core and compact outer interpolation; normalized to quoted integrated H2+He mass at nominal distance"}
    save_json(OUTPUT / "nuisance_gas_sensitivity.json", audit)
    return audit


if __name__ == "__main__":
    run(json.loads((OUTPUT / "nuisance_fit.json").read_text(encoding="utf-8")))
