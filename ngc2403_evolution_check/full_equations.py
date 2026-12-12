"""Continuum nonlinear residuals of a saved linear time-dependent candidate."""
import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_evolution_check.config import KMS_KPC_TO_MYR
from ngc2403_evolution_check.dynamics import ramp, right_hand_side, unpack_state
from ngc2403_response_check.background import background_values


def evaluation_radius(nodes):
    regular = np.linspace(nodes[0], nodes[-1], 4*(len(nodes)-1)+1)
    limits = [np.nextafter(nodes[0], nodes[-1]), np.nextafter(nodes[-1], nodes[0])]
    return np.unique(np.r_[regular, limits])


def sample_candidate(time, state, context, radius):
    work = context["work"]
    nodes, mode = work["radius"], work["settings"]["mode"]
    original = unpack_state(state, len(nodes))
    rates = unpack_state(right_hand_side(time, state, work)/KMS_KPC_TO_MYR, len(nodes))
    splines = {key: CubicSpline(nodes, value, bc_type="natural") for key, value in original.items()}
    values = {key: spline(radius) for key, spline in splines.items()}
    derivatives = {key: spline(radius, 1) for key, spline in splines.items()}
    temporal = {key: CubicSpline(nodes, rates[key], bc_type="natural")(radius)-1j*mode*work["pattern"]*value
                for key, value in values.items()}
    phase = np.exp(1j*mode*2*np.pi*np.arange(256)/256)
    physical = lambda items: {key: np.real(value[:, None]*phase) for key, value in items.items()}
    background = background_values(radius, context["background"])
    if np.any(background["omega2"] <= 0) or np.any(background["kappa2"] <= 0):
        raise ValueError("The dense residual grid has an invalid rotating equilibrium")
    return {"radius": radius, "values": values, "p": physical(values), "d": physical(derivatives),
            "a": physical({key: 1j*mode*value for key, value in values.items()}), "t": physical(temporal),
            "bg": background, "phase": phase, "settings": work["settings"], "edges": nodes[[0, -1]]}


def sample_gravity(field, data):
    if data["settings"]["mode"] != 2:
        raise ValueError("The projected full-action field contains only m0,m2,m4")
    radius, phase = data["radius"], data["phase"]
    names = ("g0_kms2_kpc", "phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc")
    values = {key: CubicSpline(field["radius_kpc"], field[key])(radius) for key in names}
    radial = values["g0_kms2_kpc"][:, None]+np.real(values["dphi2_kms2_kpc"][:, None]*phase)
    radial += np.real(values["dphi4_kms2_kpc"][:, None]*phase**2)
    tangent = np.real(2j*values["phi2_kms2"][:, None]*phase+4j*values["phi4_kms2"][:, None]*phase**2)/radius[:, None]
    return {"radial": radial, "tangent": tangent, "values": values}


def nonlinear_equations(data, gravity):
    p, d, a, t, bg = [data[key] for key in ("p", "d", "a", "t", "bg")]
    radius, cs2 = data["radius"][:, None], data["settings"]["sound_kms"]**2
    speed = radius*bg["omega"][:, None]+p["V"]
    speed_prime = (bg["kappa2"]/(2*bg["omega"])-bg["omega"])[:, None]
    logradial = bg["log_gradient"][:, None]+d["S"]/(1+p["S"])
    logangular = a["S"]/(1+p["S"])
    radial = t["U"]+p["U"]*d["U"]+speed*a["U"]/radius-speed**2/radius
    radial += gravity["radial"]+cs2*logradial
    tangent = t["V"]+p["U"]*(speed_prime+d["V"])+speed*a["V"]/radius+p["U"]*speed/radius
    tangent += gravity["tangent"]+cs2*logangular/radius
    continuity = t["S"]/(1+p["S"])+d["U"]+p["U"]/radius+a["V"]/radius
    continuity += p["U"]*logradial+speed*logangular/radius
    return {"radial": radial, "tangent": tangent, "continuity": continuity,
            "conservative_continuity": continuity*(1+p["S"])}


def linear_equations(data, gravity):
    p, d, a, t, bg = [data[key] for key in ("p", "d", "a", "t", "bg")]
    radius, omega = data["radius"][:, None], bg["omega"][:, None]
    cs2 = data["settings"]["sound_kms"]**2
    radial = t["U"]+omega*a["U"]-2*omega*p["V"]+cs2*d["S"]
    radial += gravity["radial"]-gravity["values"]["g0_kms2_kpc"][:, None]
    tangent = t["V"]+omega*a["V"]+bg["kappa2"][:, None]*p["U"]/(2*omega)
    tangent += gravity["tangent"]+cs2*a["S"]/radius
    continuity = t["S"]+omega*a["S"]+d["U"]+(1/radius+bg["log_gradient"][:, None])*p["U"]+a["V"]/radius
    return {"radial": radial, "tangent": tangent, "continuity": continuity,
            "conservative_continuity": continuity}


def residual_summary(residual, data, mask):
    radius, edges = data["radius"], data["edges"]
    interior = mask & (radius > edges[0]) & (radius < edges[1])
    force, omega = abs(data["normal_force"])[:, None], data["bg"]["omega"][:, None]
    euler = np.hypot(residual["radial"], residual["tangent"])/force
    continuity = abs(residual["continuity"][interior])/omega[interior]
    return {"max_euler_over_full_monopole_force": float(np.max(euler[mask])),
            "peak_euler_radius_kpc": float(radius[mask][np.argmax(np.max(euler[mask], axis=1))]),
            "max_interior_euler_over_full_monopole_force": float(np.max(euler[interior])),
            "max_log_continuity_over_omega": float(np.max(continuity)),
            "peak_log_continuity_radius_kpc": float(radius[interior][np.argmax(np.max(continuity, axis=1))]),
            "max_conservative_continuity_over_omega": float(np.max(abs(residual["conservative_continuity"][interior])/omega[interior])),
            "continuity_endpoints_excluded": True, "radial_samples": int(mask.sum()), "angular_samples": len(data["phase"]),
            "continuity_scope": "Open-annulus residual of the reconstructed fields, including one-sided interior boundary limits. Endpoint continuity equations are not imposed."}


def region_residuals(data, fields):
    full, tangent = [sample_gravity(fields[key], data) for key in ("full", "linear")]
    data["normal_force"] = full["values"]["g0_kms2_kpc"]
    total = nonlinear_equations(data, full)
    fluid = nonlinear_equations(data, tangent)
    linear = linear_equations(data, tangent)
    components = {"full_total": total, "continuum_linear_truncation": linear,
                  "fluid_nonlinear_remainder": {key: fluid[key]-linear[key] for key in fluid},
                  "nonlinear_gravity_remainder": {key: total[key]-fluid[key] for key in total}}
    masks = {"whole_domain": np.ones(len(data["radius"]), bool),
             "selected_region": (data["radius"] >= 2.) & (data["radius"] <= 4.5)}
    return {name: {key: residual_summary(value, data, mask) for key, value in components.items()}
            for name, mask in masks.items()}


def amplitude_report(data):
    values, radius = data["values"], data["radius"]
    density = float(np.max(abs(values["S"])))
    velocity = float(np.max(np.maximum(abs(values["U"]), abs(values["V"]))/ (radius*data["bg"]["omega"])))
    return {"max_density_fraction": density, "max_velocity_fraction": velocity,
            "minimum_density_over_axisymmetric": 1-density, "positive_density": density < 1,
            "passes_amplitude_gate": density <= .3 and velocity <= .2,
            "scope": "Necessary amplitude screen only, evaluated on the continuum interpolation."}


def sbp_linear_residual(time, state, context):
    work, kernel = context["work"], context["kernel"]
    radius, bg, settings = work["radius"], work["background"], work["settings"]
    p = unpack_state(state, len(radius))
    t = unpack_state(right_hand_side(time, state, work)/KMS_KPC_TO_MYR, len(radius))
    amplitude = settings["stellar_strength"]*ramp(time, settings["ramp_myr"])
    enthalpy = amplitude*kernel["star_phi"]+kernel["kernel"]@p["S"][1:-1]+settings["sound_kms"]**2*p["S"]
    shifted = 1j*settings["mode"]*(bg["omega"]-work["pattern"])
    radial = t["U"]+shifted*p["U"]-2*bg["omega"]*p["V"]+work["derivative"]@enthalpy
    tangent = t["V"]+shifted*p["V"]+bg["kappa2"]*p["U"]/(2*bg["omega"])+1j*settings["mode"]*enthalpy/radius
    continuity = t["S"]+shifted*p["S"]+(work["derivative"]@(bg["mass_weight"]*p["U"]))/bg["mass_weight"]
    continuity += 1j*settings["mode"]*p["V"]/radius
    return {"max_complex_euler_bound_over_monopole": float(np.max(np.hypot(abs(radial), abs(tangent))/abs(kernel["force0"]))),
            "max_continuity_over_omega_interior": float(np.max(abs(continuity[1:-1])/bg["omega"][1:-1])),
            "scope": "Algebraic closure of the saved semidiscrete equations; no continuum accuracy claim."}


def gravity_expansion_report(fields, data):
    full, linear = [sample_gravity(fields[key], data) for key in ("full", "linear")]
    r, f, a = data["radius"], full["values"], linear["values"]
    second = np.hypot(abs(a["dphi2_kms2_kpc"]), 2*abs(a["phi2_kms2"])/r)
    fourth = np.hypot(abs(f["dphi4_kms2_kpc"]), 4*abs(f["phi4_kms2"])/r)
    difference = np.hypot(abs(f["dphi2_kms2_kpc"]-a["dphi2_kms2_kpc"]), 2*abs(f["phi2_kms2"]-a["phi2_kms2"])/r)
    scale = max(float(np.max(second)), 1e-30)
    return {"max_monopole_change_over_axisymmetric_force": float(np.max(abs(f["g0_kms2_kpc"]-a["g0_kms2_kpc"])/abs(a["g0_kms2_kpc"]))),
            "peak_m2_change_over_peak_linear_m2_force": float(np.max(difference)/scale),
            "peak_m4_over_peak_linear_m2_force": float(np.max(fourth)/scale),
            "max_m4_over_full_monopole_force": float(np.max(fourth/abs(f["g0_kms2_kpc"]))),
            "scope": "Full nonlinear action projected onto m0,m2,m4 versus its analytic tangent; m6 and higher are not included."}


def gravity_gradient_error(time, state, context, fields):
    work, kernel, field = context["work"], context["kernel"], fields["linear"]
    radius = work["radius"]
    density = unpack_state(state, len(radius))["S"]
    strength = work["settings"]["stellar_strength"]*ramp(time, work["settings"]["ramp_myr"])
    potential = strength*kernel["star_phi"]+kernel["kernel"]@density[1:-1]
    analytic = CubicSpline(field["radius_kpc"], field["dphi2_kms2_kpc"])(radius)
    exact_potential = CubicSpline(field["radius_kpc"], field["phi2_kms2"])(radius)
    scale = max(float(np.max(np.hypot(abs(analytic), 2*abs(exact_potential)/radius))), 1e-30)
    sbp = work["derivative"]@potential-analytic
    cubic = CubicSpline(radius, potential, bc_type="natural")(radius, 1)-analytic
    return {"kernel_potential_superposition_error_over_peak": float(np.max(abs(potential-exact_potential))/max(np.max(abs(exact_potential)), 1e-30)),
            "sbp_radial_force_error_over_peak_linear_m2_force": float(np.max(abs(sbp))/scale),
            "cubic_radial_force_error_over_peak_linear_m2_force": float(np.max(abs(cubic))/scale),
            "sbp_radial_force_error_over_axisymmetric_force": float(np.max(abs(sbp)/abs(kernel["force0"]))),
            "scope": "Same nodal potential versus the analytic tangent radial force; independent of nonlinear source expansion."}
