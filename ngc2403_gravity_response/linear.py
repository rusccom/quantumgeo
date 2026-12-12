"""Analytic m2 variation of the same GQUMOND action about an axisymmetric source."""
import numpy as np

from gqumond_screening_check.response import nu_log_derivative, response
from ngc2403_gravity_response.action import TENSOR, VECTOR
from ngc2403_gravity_response.newtonian import harmonic_jet, source_coefficients
from ngc2403_gravity_response.solver import solve_response, validate_options, validate_source
from ngc2403_gravity_response.weak import flux_moments, weak_solution


def tensor_product(first, second):
    diagonal = sum(first[key]*second[key] for key in ("rr", "thetatheta", "phiphi"))
    return diagonal+2*sum(first[key]*second[key] for key in ("rtheta", "rphi", "thetaphi"))


def action_coefficients(jet, options):
    u = sum(jet[key]**2 for key in VECTOR)
    total = u+options["ell_kpc"]**2*tensor_product(jet, jet)
    if np.any(total <= 0):
        raise ValueError("The action derivative needs a nonzero force or Hessian invariant")
    fraction = u/total
    s = np.sqrt(total)/options["a0_kms2_kpc"]
    excess, _, difference = response(s)
    derivative = nu_log_derivative(s)
    c_log = derivative-2*difference
    return {"total": total, "fraction": fraction, "difference": difference,
            "alpha": 1+excess-(1-fraction)*difference, "beta": fraction*difference,
            "alpha_log": derivative-(1-fraction)*c_log, "beta_log": fraction*c_log}


def prepare_linear(prepared, parameters=None):
    if parameters and set(parameters)-{"a0_kms2_kpc", "ell_kpc"}:
        raise ValueError("Changing the spatial grid requires prepare_background")
    options = prepared["options"] | (parameters or {})
    validate_options(options)
    jet = {key: np.real(value) for key, value in prepared["background_jet"].items()}
    return prepared | {"options": options, "linear_jet": jet, "linear_coefficients": action_coefficients(jet, options)}


def variation_flux(jet, changed, coefficients, length):
    du = 2*sum(jet[key]*changed[key] for key in VECTOR)
    dd = du+2*length**2*tensor_product(jet, changed)
    df = (du-coefficients["fraction"]*dd)/coefficients["total"]
    dlogs = dd/(2*coefficients["total"])
    da = coefficients["alpha_log"]*dlogs+coefficients["difference"]*df
    db = coefficients["beta_log"]*dlogs+coefficients["difference"]*df
    vector = {key: coefficients["alpha"]*changed[key]+da*jet[key] for key in VECTOR}
    tensor = {key: length**2*(coefficients["beta"]*changed[key]+db*jet[key]) for key in TENSOR}
    return vector, tensor


def normalized_direction(prepared, star, gas):
    source = prepared["source"]
    star, gas = np.asarray(star, complex), np.asarray(gas, complex)
    if star.shape != source["radius_kpc"].shape or gas.shape != star.shape:
        raise ValueError("Tangent sources must use the prepared source radial grid")
    peak = max(float(np.max(abs(star)/source["star_surface0_msun_pc2"])),
               float(np.max(abs(gas)/source["gas_surface0_msun_pc2"])))
    if not np.isfinite(peak):
        raise ValueError("Tangent source components must be finite")
    if peak == 0:
        return source, 0.
    scale = peak/.1
    normalized = source | {"star_surface2_msun_pc2": star/scale, "gas_surface2_msun_pc2": gas/scale}
    validate_source(normalized)
    return normalized, scale


def variation_moments(prepared, changed):
    output = {}
    for start in range(0, len(prepared["radius_kpc"]), 128):
        jet = {key: value[start:start+128] for key, value in prepared["linear_jet"].items()}
        delta = {key: value[start:start+128] for key, value in changed.items()}
        coefficients = {key: value[start:start+128] for key, value in prepared["linear_coefficients"].items()}
        vector, tensor = variation_flux(jet, delta, coefficients, prepared["options"]["ell_kpc"])
        chunk = flux_moments(vector, tensor, prepared["bases"][2])
        for key, value in chunk.items():
            output.setdefault(key, []).append(value)
    return {key: np.concatenate(value) for key, value in output.items()}


def linear_harmonic(prepared, star2, gas2):
    source, scale = normalized_direction(prepared, star2, gas2)
    radius, basis = prepared["radius_kpc"], prepared["bases"][2]
    if scale == 0:
        zero = np.zeros((len(radius), len(basis["degree"])), complex)
        return {"potential": zero[:, 0], "first": zero[:, 0],
                "potential_coefficients": zero, "first_coefficients": zero}
    coefficients = source_coefficients(source, (radius, basis), 2)
    jet = harmonic_jet(radius, coefficients, basis)
    calculated = weak_solution(radius, variation_moments(prepared, jet), basis)
    return {key: scale*value for key, value in calculated.items()}


def linear_response(prepared, star2, gas2):
    """Pointwise midplane observables of the single three-dimensional tangent."""
    field = linear_harmonic(prepared, star2, gas2)
    return {"phi2_kms2": field["potential"], "dphi2_kms2_kpc": field["first"]}


def finite_difference_probe(prepared, star, gas, fraction=1e-4):
    """Independent full-action diagnostic; never used by the linear solver."""
    normalized, scale = normalized_direction(prepared, star, gas)
    if scale == 0:
        raise ValueError("The finite-difference diagnostic needs a nonzero direction")
    step = fraction/.1
    star = normalized["star_surface2_msun_pc2"]
    gas = normalized["gas_surface2_msun_pc2"]
    positive = prepared | {"source": normalized | {"star_surface2_msun_pc2": step*star}}
    negative = prepared | {"source": normalized | {"star_surface2_msun_pc2": -step*star}}
    plus, minus = solve_response(positive, step*gas), solve_response(negative, -step*gas)
    return {key: scale*(plus[key]-minus[key])/(2*step) for key in ("phi2_kms2", "dphi2_kms2_kpc")}


def derivative_diagnostic(prepared, star, gas, fraction=1e-4):
    analytic = linear_response(prepared, star, gas)
    difference = finite_difference_probe(prepared, star, gas, fraction)
    errors = {key: float(np.max(abs(analytic[key]-difference[key]))/max(np.max(abs(analytic[key])), 1e-30)) for key in analytic}
    return {"probe_peak_surface_fraction": fraction, "relative_error_over_peak": errors,
            "passes_1e_minus6": max(errors.values()) < 1e-6,
            "scope": "Analytic complex Re-amplitude versus symmetric full-action variation; no azimuth factor in the analytic projection."}
