"""Reproduce nominal-field, gas-positivity and synthetic-flux diagnostics."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from gqumond_disk_check.action_field import qumond_force
from gqumond_disk_check.data_loader import GALAXIES
from gqumond_disk_check.density_profile import profile_mass, radial_profile, surface_density
from gqumond_disk_check.disk_model import at_observations, build_model, combined_jet
from gqumond_disk_check.evaluation import model_data
from gqumond_disk_check.joint_fit import fit_parameters
from gqumond_disk_check.multipoles import potential_jet
from gqumond_disk_check.nuisance_baryons import KEYS, direct_coefficients, inclined_profiles
from gqumond_disk_check.run import OUTPUT, save_json
from gqumond_disk_check.scans import default_settings
from gqumond_disk_check.synthetic_reprojection import reprojection_check


def smoothed(component):
    return radial_profile(component["radius_kpc"], component["surface"])


def gas_positivity(total, atomic):
    radius = np.geomspace(1e-7, 1000, 10001)
    sigma_total = surface_density(radius, smoothed(total))
    sigma_hi = surface_density(radius, smoothed(atomic))
    minimum = sigma_total - 0.5 * sigma_hi
    molecular = sigma_total - sigma_hi
    negative = molecular < -1e-10
    return {"radial_range_kpc": [1e-7, 1000], "radial_samples": len(radius),
            "minimum_gas_at_hi_factor_05_msun_pc2": float(minimum.min()),
            "negative_total_gas_samples": int(np.sum(minimum < 0)),
            "minimum_effective_h2_msun_pc2": float(molecular.min()),
            "negative_effective_h2_samples_below_minus_1e10": int(np.sum(negative)),
            "negative_effective_h2_radius_kpc": radius[negative].tolist(),
            "meaning": "Effective H2 = log-spline(total) minus log-spline(HI), not an independently positive component"}


def profile_record(data, offset):
    nominal = data["metadata"]["inclination_deg"]
    stars, total, atomic = inclined_profiles(data, nominal + offset)
    ratio = np.cos(np.deg2rad(nominal + offset)) / np.cos(np.deg2rad(nominal))
    before = profile_mass(smoothed(data["stars"]))
    after = profile_mass(smoothed(stars))
    return {"inclination_deg": nominal + offset, "offset_deg": offset,
            "gas": gas_positivity(total, atomic), "stellar_mass_ratio": float(after / before),
            "stellar_reprojection": reprojection_check(data["stars"], ratio)}


def nominal_profiles(data):
    stars, total, atomic = inclined_profiles(data, data["metadata"]["inclination_deg"])
    gas = data["gas"]
    return {"same_hi_radius_grid": bool(np.allclose(atomic["radius_kpc"], gas["radius_kpc"])),
            "max_hi_node_difference_msun_pc2": float(np.max(np.abs(atomic["surface"] - gas["hi_msun_pc2"]))),
            "max_total_node_difference_msun_pc2": float(np.max(np.abs(total["surface"] - gas["sigma_msun_pc2"]))),
            "max_h2_node_difference_msun_pc2": float(np.max(np.abs(total["surface"] - atomic["surface"] - gas["h2_msun_pc2"]))),
            "max_star_node_difference_lsun_pc2": float(np.max(np.abs(stars["surface"] - data["stars"]["surface"])))}


def nominal_velocity(model, data, jet, parameters):
    force = qumond_force(model["radius"], jet, model["angular"], parameters["a0"])
    return at_observations(model, force, data["observations"]["radius_kpc"])


def nominal_field(data, settings, values):
    parameters, ml = fit_parameters(values[0]), values[1]
    model = build_model(data, settings)
    old = nominal_velocity(model, data, combined_jet(model, ml), parameters)
    coefficients, _ = direct_coefficients(data, data["metadata"]["inclination_deg"],
                                           (model["radius"], model["angular"]), settings)
    combined = np.einsum("c,cdrl->drl", [ml, 1., 0.], coefficients)
    jet = potential_jet(model["radius"], dict(zip(KEYS, combined)), model["angular"])
    new = nominal_velocity(model, data, jet, parameters)
    return {"a0_m_s2": parameters["a0_m_s2"], "mass_to_light": float(ml),
            "max_absolute_velocity_difference_km_s": float(np.max(np.abs(new - old))),
            "rms_velocity_difference_km_s": float(np.sqrt(np.mean((new - old)**2))),
            "maximum_difference_over_measurement_sigma": float(np.max(np.abs(new - old) / data["observations"]["error_kms"])),
            "reference_qumond_km_s": old.tolist(), "nuisance_nominal_qumond_km_s": new.tolist()}


def galaxy_record(name, settings, values):
    data = model_data(name)
    record = {"name": name, "nominal_profiles": nominal_profiles(data),
              "inclinations": [profile_record(data, offset) for offset in (-12, 0, 12)],
              "nominal_curve": nominal_field(data, settings, values)}
    print(json.dumps({"name": name, "curve_difference_kms": record["nominal_curve"]["max_absolute_velocity_difference_km_s"]}), flush=True)
    return record


def main():
    settings = default_settings()
    prior = json.loads((OUTPUT / "joint_fit.json").read_text(encoding="utf-8"))
    values = prior["screened_fit"]["values"]
    rows = [galaxy_record(name, settings, (values[0], values[index + 1]))
            for index, name in enumerate(GALAXIES)]
    result = {"settings": settings, "galaxies": rows,
              "scope": "Independent nominal implementation equivalence and sampled density audit, not a statistical fit",
              "gas_domain": "HI factor >=0.5 and H2 factor fixed to 1; additional H2 scaling requires a separate positivity audit",
              "stellar_geometry": "Flux-preserving synthetic axisymmetric image; source archives do not contain 2D stellar geometry"}
    save_json(OUTPUT / "nuisance_profile_audit.json", result)


if __name__ == "__main__":
    main()
