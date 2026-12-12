"""One radial basis for free and fixed first-harmonic comparisons."""
import numpy as np

from ngc2403_forward_check.control import control_knots, sample_weights
from ngc2403_forward_check.emission import line_centers

MODES = ("c1", "s1", "c2", "s2", "c3", "s3")


def harmonic(theta, mode):
    function = np.cos if mode[0] == "c" else np.sin
    return function(int(mode[1]) * theta)


def mode_design(stamps, knots, mode):
    factor = stamps["weight"] * harmonic(stamps["theta"], mode)
    return np.array([np.sum(factor * np.interp(stamps["radius"], knots, row), axis=1)
                     for row in np.eye(len(knots))]).T


def build_problem(context, stamps):
    knots = control_knots(context)
    return {"knots": knots, "stamps": stamps, "weight": sample_weights(context),
            "design": {mode: mode_design(stamps, knots, mode) for mode in MODES},
            "fixed": np.sum(stamps["weight"] * line_centers(stamps, context["theory"]), axis=1)}


def specifications(bound=10.):
    return {"fixed_circular": {"fixed": True, "modes": (), "bound": bound},
            "circular_control": {"fixed": False, "modes": ("c1",), "bound": bound},
            "fixed_radial": {"fixed": True, "modes": ("s1",), "bound": bound},
            "radial_control": {"fixed": False, "modes": ("c1", "s1"), "bound": bound},
            "fixed_harmonic": {"fixed": True, "modes": MODES[1:], "bound": bound},
            "harmonic_control": {"fixed": False, "modes": MODES, "bound": bound}}


def line_field(context, stamps, spec, solution):
    result = (line_centers(stamps, context["theory"]) if spec["fixed"]
              else np.full_like(stamps["radius"], context["theory"]["systemic_kms"]))
    coefficients = np.asarray(solution["coefficients_los_kms"]).reshape(len(spec["modes"]), len(solution["knots"]))
    for mode, values in zip(spec["modes"], coefficients):
        result += np.interp(stamps["radius"], solution["knots"], values) * harmonic(stamps["theta"], mode)
    return result


def subset_stamps(stamps, keep):
    return {key: value[keep] for key, value in stamps.items() if isinstance(value, np.ndarray)}
