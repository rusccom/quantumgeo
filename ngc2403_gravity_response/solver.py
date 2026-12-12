"""Source-preserving cached Newtonian background and repeated nonlinear responses."""
import numpy as np

from ngc2403_gravity_response.action import projected_moments
from ngc2403_gravity_response.harmonics import angular_basis
from ngc2403_gravity_response.newtonian import harmonic_jet, source_coefficients
from ngc2403_gravity_response.radial_grid import build_radial_grid
from ngc2403_gravity_response.weak import weak_solution

DEFAULT = {"r_min_kpc": 1e-6, "r_max_kpc": 300., "radial_count": 1001,
           "max_degree": 80, "angular_count": 128, "azimuth_count": 16,
           "a0_kms2_kpc": 1.719888861278138*3085.677581491367, "ell_kpc": .0001}


def validate_options(options):
    if options["a0_kms2_kpc"] <= 0 or options["ell_kpc"] < 0:
        raise ValueError("a0 must be positive and ell must be nonnegative")
    if options["azimuth_count"] < 12 or options["azimuth_count"] % 2:
        raise ValueError("Use at least twelve equally spaced azimuth nodes and an even count")
    if options["max_degree"] < 4 or options["max_degree"] % 2 or options["angular_count"] <= options["max_degree"]/2:
        raise ValueError("Use even lmax>=4 and sufficient Gaussian angular quadrature")
    if options["r_min_kpc"] <= 0 or options["r_max_kpc"] <= options["r_min_kpc"] or options["radial_count"] < 5:
        raise ValueError("Positive increasing radial bounds and at least five radial nodes are required")


def validate_source(source):
    radius = np.asarray(source["radius_kpc"])
    if radius[0] != 0 or np.any(np.diff(radius) <= 0):
        raise ValueError("Source radius must start at zero and increase strictly")
    for component in ("star", "gas"):
        sigma = np.asarray(source[component+"_surface0_msun_pc2"])
        second = np.asarray(source.get(component+"_surface2_msun_pc2", np.zeros(len(radius))))
        if sigma.shape != radius.shape or second.shape != radius.shape or np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
            raise ValueError("Each component needs a positive finite surface0 on the same radial grid")
        if source[component+"_height_kpc"] <= 0 or np.any(~np.isfinite(second)) or np.any(np.abs(second) > sigma):
            raise ValueError("Each finite-height component must have |surface2|<=surface0")
        if np.any(np.abs(second[[0, -1]]) > 1e-12*sigma[[0, -1]]):
            raise ValueError("Source m2 must already be regular at R=0 and tapered to zero at the last source radius")


def radial_nodes(options):
    bounds = (options["r_min_kpc"], options["r_max_kpc"])
    local = options.get("radial_refinement")
    if local is None:
        return np.geomspace(*bounds, options["radial_count"])
    interval = (local["inner_kpc"], local["outer_kpc"])
    return build_radial_grid(bounds, interval, local["step_kpc"], options["radial_count"])


def prepare_background(source, settings=None):
    validate_source(source)
    options = DEFAULT | ({} if settings is None else settings)
    validate_options(options)
    radius = radial_nodes(options)
    bases = {m: angular_basis(m, options["max_degree"], options["angular_count"]) for m in (0, 2, 4)}
    coefficients = source_coefficients(source, (radius, bases[0]), 0)
    jet = harmonic_jet(radius, coefficients, bases[0])
    second = source_coefficients(source, (radius, bases[2]), 2)
    return {"radius_kpc": radius, "source": source, "options": options, "bases": bases, "background_jet": jet,
            "newtonian_background": coefficients, "fixed_m2": second,
            "fixed_m2_jet": harmonic_jet(radius, second, bases[2])}


def complete_moments(prepared, perturbation, options):
    output = {m: {} for m in prepared["bases"]}
    count = len(prepared["radius_kpc"])
    for start in range(0, count, 32):
        background = {key: value[start:start+32] for key, value in prepared["background_jet"].items()}
        changed = {key: value[start:start+32] for key, value in perturbation.items()}
        chunk = projected_moments(background, changed, prepared["bases"], options)
        for m, moments in chunk.items():
            for key, value in moments.items():
                output[m].setdefault(key, []).append(value)
    return {m: {key: np.concatenate(value) for key, value in moments.items()} for m, moments in output.items()}


def solve_response(prepared, gas2=None, parameters=None):
    source = prepared["source"] if gas2 is None else prepared["source"] | {"gas_surface2_msun_pc2": np.asarray(gas2, complex)}
    validate_source(source)
    if parameters and set(parameters)-{"a0_kms2_kpc", "ell_kpc", "azimuth_count"}:
        raise ValueError("Changing the spatial grid requires prepare_background")
    options = prepared["options"] | ({} if parameters is None else parameters)
    validate_options(options)
    radius, bases = prepared["radius_kpc"], prepared["bases"]
    coefficients = prepared["fixed_m2"] if gas2 is None else source_coefficients(source, (radius, bases[2]), 2)
    perturbation = prepared["fixed_m2_jet"] if gas2 is None else harmonic_jet(radius, coefficients, bases[2])
    moments = complete_moments(prepared, perturbation, options)
    result = {m: weak_solution(radius, record, bases[m]) for m, record in moments.items()}
    return {"radius_kpc": radius, "g0_kms2_kpc": result[0]["first"].real, "phi0_kms2": result[0]["potential"].real,
            "phi2_kms2": result[2]["potential"], "dphi2_kms2_kpc": result[2]["first"],
            "phi4_kms2": result[4]["potential"], "dphi4_kms2_kpc": result[4]["first"],
            "harmonics": result, "newtonian_m2": coefficients, "options": options}


def solve_gravity(source, settings=None):
    return solve_response(prepare_background(source, settings))
