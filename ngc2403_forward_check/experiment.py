"""Forward scenarios, using one physical emission and observation implementation."""
import numpy as np

from ngc2403_forward_check.control import control_design, fit_control, sample_weights
from ngc2403_forward_check.diagnostics import comparison, point_stamps
from ngc2403_forward_check.emission import emission_stamps
from ngc2403_forward_check.inputs import ROOT
from ngc2403_forward_check.spectra import evaluate_spectra


def dense_curve(context):
    path = ROOT / "ngc2403_baryon_check/results/curves.npz"
    with np.load(path) as curves:
        radius = curves["radius_nominal_kpc"]
        velocity = curves["dense_overlap_gqumond_nominal_kms"]
    return context["theory"] | {"radius": radius, "amplitude": velocity * np.sin(np.deg2rad(63.0))}


def refined_control(context, stamps, settings):
    curve = fit_control(context, stamps)
    design = control_design(stamps, curve["radius"])
    weight = np.sqrt(sample_weights(context))
    changes = []
    for _ in range(3):
        result = evaluate_spectra(context, stamps, curve, settings)
        residual = context["observed"] - result["gaussian"]
        delta = np.linalg.lstsq(design * weight[:, None], residual * weight, rcond=None)[0]
        changes.append(float(np.max(np.abs(delta))))
        curve["amplitude"] += delta
        if changes[-1] < .002:
            break
    if np.any(curve["amplitude"] <= 0):
        raise ValueError("Refined empirical control has a nonpositive speed")
    return curve | {"gaussian_refinement_max_delta_kms": changes,
                    "refinement_converged": changes[-1] < .002,
                    "fit_convention": "Sector-balanced beam-centroid initialization followed by Gaussian-estimator corrections using the centroid design as an approximate Jacobian"}


def scenario_definitions():
    baseline = {"width_kms": 10., "iterations": 30, "sampling": 1}
    return {"nominal": baseline, "narrow_lines": baseline | {"width_kms": 6.},
            "broad_lines": baseline | {"width_kms": 16.},
            "brightness_10_iterations": baseline | {"iterations": 10},
            "half_pixel_quadrature": baseline | {"sampling": 2},
            "extra_hanning_sensitivity": baseline | {"extra_hanning": True}}


def run_curve(context, stamps, curve, settings):
    predicted = evaluate_spectra(context, stamps, curve, settings)
    direct = evaluate_spectra(context, point_stamps(context), curve, settings)
    return comparison(context, predicted, direct), predicted


def run_scenarios(context, latent):
    output, arrays = {}, {}
    for name, settings in scenario_definitions().items():
        stamps = emission_stamps(context, latent[settings["iterations"]]["image"], settings["sampling"])
        summary, predicted = run_curve(context, stamps, context["theory"], settings)
        output[name] = summary | {"settings": settings, "stencil_points": stamps["stencil_size"]}
        arrays[name + "_velocity_kms"] = predicted["gaussian"]
        if name == "nominal":
            arrays["nominal_spectra"] = predicted["profiles"]
        print({"scenario": name, "max_ring_beam_kms": summary["max_abs_ring_beam_shift_kms"]}, flush=True)
    return output, arrays


def run_controls(context, latent):
    settings = scenario_definitions()["nominal"]
    stamps = emission_stamps(context, latent[30]["image"])
    empirical = refined_control(context, stamps, settings)
    curves = {"empirical_control": empirical, "dense_stellar_shape": dense_curve(context)}
    output, arrays = {}, {}
    for name, curve in curves.items():
        summary, predicted = run_curve(context, stamps, curve, settings)
        output[name] = summary | {"curve": curve, "settings": settings}
        arrays[name + "_velocity_kms"] = predicted["gaussian"]
        arrays[name + "_spectra"] = predicted["profiles"]
        print({"control": name, "los_rms_kms": summary["sector_balanced_los_rms_kms"]}, flush=True)
    return output, arrays
