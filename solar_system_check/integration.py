"""Independent Binet orbit integrations, including controlled amplification."""
import numpy as np
from scipy.integrate import solve_ivp

from force_laws import ANOMALIES
from precession import gauss_shift


def pericentre(phi, state):
    return state[1]


pericentre.direction = -1


def binet_rhs(planet, model, scale, boost):
    p = planet["a_m"] * (1 - planet["e"] ** 2)

    def rhs(phi, state):
        g_newton = planet["gm"] * (state[0] / p) ** 2
        relative = ANOMALIES[model](g_newton, scale) / g_newton
        return (state[1], 1 - state[0] + boost * relative)

    return rhs


def orbit_shift(planet, law, boost, tolerance):
    rhs = binet_rhs(planet, law[0], law[1], boost)
    solution = solve_ivp(rhs, (0, 6.5 * np.pi), (1 + planet["e"], 0),
                         method="DOP853", rtol=tolerance, atol=tolerance / 10,
                         max_step=0.08, events=pericentre)
    if not solution.success:
        raise RuntimeError(solution.message)
    periapses = solution.t_events[0]
    periapses = periapses[periapses > np.pi]
    if len(periapses) != 3:
        raise RuntimeError("Expected three non-initial periapses")
    shift = np.mean(np.diff(periapses)) - 2 * np.pi
    return float(shift)


def integration_row(planet, law, boost, tolerance):
    baseline = orbit_shift(planet, law, 0, tolerance)
    measured = orbit_shift(planet, law, boost, tolerance) - baseline
    expected, _ = gauss_shift(planet, *law)
    inferred = measured / boost
    return {"planet": planet["name"], "model": law[0], "boost": boost,
            "rtol": tolerance, "newtonian_shift_rad": baseline,
            "inferred_shift_rad": inferred, "gauss_shift_rad": expected,
            "relative_difference": abs(inferred / expected - 1)}


def validate_orbit(planet, law):
    g_newton = planet["gm"] / planet["a_m"] ** 2
    fraction = ANOMALIES[law[0]](g_newton, law[1]) / g_newton
    boosts = [target / fraction for target in (1e-5, 5e-6, 2.5e-6)]
    rows = [integration_row(planet, law, boost, 2e-12) for boost in boosts]
    rows.append(integration_row(planet, law, boosts[-1], 2e-13))
    if law[0] == "dt":
        rows.append(integration_row(planet, law, 1, 2e-13))
    return rows


def extrapolate(rows):
    coarse = 2 * rows[1]["inferred_shift_rad"] - rows[0]["inferred_shift_rad"]
    fine = 2 * rows[2]["inferred_shift_rad"] - rows[1]["inferred_shift_rad"]
    expected = rows[0]["gauss_shift_rad"]
    return {"planet": rows[0]["planet"], "model": rows[0]["model"],
            "method": "Richardson limit of amplified anomaly; first-order response",
            "shift_rad": fine, "relative_error": abs(fine / expected - 1),
            "extrapolation_change": abs((fine - coarse) / expected),
            "tolerance_change": abs((rows[3]["inferred_shift_rad"]
                                     - rows[2]["inferred_shift_rad"]) / expected)}
