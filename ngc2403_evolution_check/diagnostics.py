"""Physical applicability and separate spatial/temporal error measurements."""
import numpy as np

from ngc2403_evolution_check.dynamics import unpack_state


def amplitude_history(states, work):
    radius, bg = work["radius"], work["background"]
    values = unpack_state(states, len(radius))
    mask = (radius >= 2.) & (radius <= 4.5)
    density = np.max(abs(values["S"]), axis=1)
    speed = np.maximum(abs(values["U"]), abs(values["V"]))/(radius*bg["omega"])
    return {"max_density_fraction": density, "max_velocity_fraction": np.max(speed, axis=1),
            "selected_max_density_fraction": np.max(abs(values["S"][:, mask]), axis=1),
            "selected_max_U_kms": np.max(abs(values["U"][:, mask]), axis=1),
            "selected_max_V_kms": np.max(abs(values["V"][:, mask]), axis=1)}


def first_crossing(times, values, limit):
    crossed = np.flatnonzero(values > limit)
    if len(crossed) == 0:
        return {"crossed": False, "through_myr": float(times[-1])}
    index = int(crossed[0])
    return {"crossed": True, "bracket_myr": [float(times[max(index-1, 0)]), float(times[index])], "limit": limit}


def physical_remainder(state, work):
    radius, derivative = work["radius"], work["derivative"]
    values = unpack_state(state, len(radius))
    phase = np.exp(2j*np.pi*work["settings"]["mode"]*np.arange(128)/128)
    p = {key: np.real(value[:, None]*phase) for key, value in values.items()}
    d = {key: np.real((derivative@value)[:, None]*phase) for key, value in values.items()}
    a = {key: np.real(1j*work["settings"]["mode"]*value[:, None]*phase) for key, value in values.items()}
    if np.max(abs(values["S"])) >= 1:
        return {"available": False, "reason": "negative_density"}
    r, cs2 = radius[:, None], work["settings"]["sound_kms"]**2
    radial = p["U"]*d["U"]+(p["V"]*a["U"]-p["V"]**2)/r-cs2*p["S"]*d["S"]/(1+p["S"])
    tangent = p["U"]*d["V"]+(p["V"]*a["V"]+p["U"]*p["V"])/r-cs2*p["S"]*a["S"]/(r*(1+p["S"]))
    gamma = work["background"]["mass_weight"]
    continuity = derivative@(gamma[:, None]*p["S"]*p["U"])/gamma[:, None]+(p["S"]*a["V"]+p["V"]*a["S"])/r
    force = np.maximum(abs(work["background"]["omega"]**2*radius), 1e-20)[:, None]
    return {"available": True, "max_quadratic_euler_over_centripetal": float(np.max(np.hypot(radial, tangent)[1:-1]/force[1:-1])),
            "max_quadratic_continuity_over_omega": float(np.max(abs(continuity[1:-1])/work["background"]["omega"][1:-1, None])),
            "scope": "Fluid nonlinear terms only, with the SBP radial derivative; full nonlinear gravity and truncation residual are separate."}


def history_summary(times, states, work):
    values = amplitude_history(states, work)
    return {"time_samples": len(times), "duration_myr": float(times[-1]),
            "density_smallness": first_crossing(times, values["max_density_fraction"], .3),
            "velocity_smallness": first_crossing(times, values["max_velocity_fraction"], .2),
            "density_positivity": first_crossing(times, values["max_density_fraction"], 1.),
            "peak_density_fraction": float(np.max(values["max_density_fraction"])),
            "peak_selected_density_fraction": float(np.max(values["selected_max_density_fraction"])),
            "last_sample_remainder": physical_remainder(states[-1], work),
            "interpretation": "Formal linear evolution after a failed gate is saved for diagnostics only. Passing amplitude gates alone does not establish nonlinear validity."}


def step_comparison(first, second, radius):
    a, b = unpack_state(first, len(radius)), unpack_state(second, len(radius))
    mask = (radius >= 2.) & (radius <= 4.5)
    return {region: {"max_"+key+"_difference": float(np.max(abs(a[key][..., selected]-b[key][..., selected]))) for key in a}
            for region, selected in (("whole_domain", np.ones(len(radius), bool)), ("selected_region", mask))}
