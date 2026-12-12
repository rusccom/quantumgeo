"""Quantify LOS emission outside the actually supported circular-curve radii."""
import numpy as np

from ngc2403_vertical_check.config import scenarios
from ngc2403_vertical_check.geometry import layer_geometry, sightlines


def domain_weights(layer, curve):
    radius, weight = layer["radius"], layer["weight"]
    return {"below": np.sum(weight * (radius < min(curve["radius"])), axis=(1, 2)),
            "above": np.sum(weight * (radius > max(curve["radius"])), axis=(1, 2))}


def height_support(context, stamps, height, order):
    output = {label: {"below": [], "above": []} for label in context["curves"]}
    for start in range(0, len(context["indices"]), 8):
        portion = {key: value[start:start + 8] for key, value in stamps.items()}
        layer = layer_geometry(context, portion, height, order)
        for label, curve in context["curves"].items():
            values = domain_weights(layer, curve)
            for key in values:
                output[label][key].append(values[key])
    return {label: {key: np.concatenate(value) for key, value in record.items()} for label, record in output.items()}


def fraction_record(values):
    outside = values["below"] + values["above"]
    return {"below_mean": float(np.mean(values["below"])), "below_max": float(np.max(values["below"])),
            "above_mean": float(np.mean(values["above"])), "above_max": float(np.max(values["above"])),
            "outside_quantiles": np.quantile(outside, [.1, .5, .9]).tolist(), "outside_max": float(np.max(outside))}


def scenario_record(name, label, cache):
    parameters = scenarios()[name]
    thin = cache[parameters["thin_fwhm_kpc"]][label]
    halo = cache[parameters["halo_fwhm_kpc"]][label]
    fraction = parameters["halo_fraction"]
    total = {key: (1 - fraction) * thin[key] + fraction * halo[key] for key in thin}
    return {"scenario": name, "curve": label, "halo_fraction": fraction,
            "thin_phase": fraction_record(thin), "halo_phase": fraction_record(halo),
            "total_projected_emission": fraction_record(total)}


def emission_support(context, latent, selected):
    heights = sorted({scenarios()[name][key] for name in selected for key in ("thin_fwhm_kpc", "halo_fwhm_kpc")})
    output = {}
    for mode, image in (("point", None), ("full_beam", latent)):
        stamps = sightlines(context, image)
        cache = {height: height_support(context, stamps, height, 65) for height in heights}
        output[mode] = [scenario_record(name, label, cache) for name in selected for label in context["curves"]]
    output["curve_radius_bounds_nominal_kpc"] = {label: [min(curve["radius"]), max(curve["radius"])] for label, curve in context["curves"].items()}
    output["quadrature"] = {"order": 65, "status": "Approximate diagnostic fractions from indicator-weighted Gaussian quadrature; discontinuous support indicators are not separately convergence-certified. Interpret at percentage-scale precision."}
    output["interpretation"] = "Fractions of conditional emitted flux, not independent observations; outside means inherited constant-speed continuation. Empirical halo shapes depend materially on unmeasured inner/outer continuation."
    return output
