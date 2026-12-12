"""Finite-shell boundary correction distinguishes density shells from the compact integral."""
import numpy as np
from scipy.integrate import quad

from qumond_efe_check.quadrupole import angular_integral, angular_rule
from radial_origin import boundary_coefficient, integrate_shell


def shell_comparison(bounds, parameters):
    low, high = bounds
    external = parameters["eN"]
    density = integrate_shell((np.log(low), np.log(high)), external)
    points = [point for point in [np.sqrt(external)] if 1 / high < point < 1 / low]
    q = quad(angular_integral, 1 / high, 1 / low, args=(external, angular_rule(64)),
             epsabs=1e-11, points=points)[0]
    boundary = boundary_coefficient(np.log(high), external) - boundary_coefficient(np.log(low), external)
    return {"r_low_over_rM": low, "r_high_over_rM": high,
            "physical_shell_coefficient": density, "compact_shell_coefficient": -1.5 * q,
            "boundary_coefficient": boundary,
            "physical_minus_compact_minus_boundary": density + 1.5 * q - boundary}


def boundary_checks(parameters):
    return [shell_comparison(bounds, parameters) for bounds in ((0.1, 0.8), (0.8, 1.2), (1.2, 10))]
