"""Direct linear gas-gravity closure and separate full-action verification."""
from time import perf_counter
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import LinearOperator, gmres

from ngc2403_gravity_response import prepare_background, solve_gravity
from ngc2403_gravity_response import solve_response as gravity_response
from ngc2403_gravity_response.linear import linear_response, prepare_linear
from ngc2403_response_check.background import make_background
from ngc2403_response_check.config import CRITERIA
from ngc2403_response_check.solver import amplitudes, solve_response
from ngc2403_response_check.validity import nonlinear_equations, potential_harmonic_check, response_diagnostics

DEFAULT = {"seconds": 600., "relative_tolerance": 1e-5, "restart": 60, "cycles": 2,
           "gravity": {"radial_count": 1801, "max_degree": 512, "angular_count": 768}}


def pack(values):
    return np.r_[values.real, values.imag]


def unpack(values):
    real, imaginary = np.split(np.asarray(values).ravel(), 2)
    return real + 1j*imaginary


def check_budget(work):
    if perf_counter()-work["started"] > work["options"]["seconds"]:
        raise TimeoutError("Linear coupling exceeded its declared elapsed-time budget")


def coupling_options(options):
    if options and set(options)-set(DEFAULT):
        raise ValueError("Unknown linear coupling options: "+str(set(options)-set(DEFAULT)))
    chosen = DEFAULT | (options or {})
    chosen["gravity"] = DEFAULT["gravity"] | (chosen["gravity"] or {})
    return chosen


def workspace(source, settings, options):
    if settings["boundary"] != "density" or settings["mode"] != 2:
        raise ValueError("Linear coupling requires m=2 and zero density at both edges")
    zero = np.zeros_like(source["radius_kpc"], dtype=complex)
    axis = source | {"star_surface2_msun_pc2": zero, "gas_surface2_msun_pc2": zero}
    inside = (source["radius_kpc"] > settings["inner_kpc"]) & (source["radius_kpc"] < settings["outer_kpc"])
    return {"source": source, "axis_source": axis, "settings": settings, "options": coupling_options(options),
            "inside": inside, "zero": zero, "started": perf_counter(), "field_calls": 0,
            "operator_calls": 0, "full_field_calls": 0, "linear_field_calls": 0,
            "history": [], "candidate": np.zeros(2*int(inside.sum()))}


def gravity_call(work, star, gas):
    check_budget(work)
    source = work["axis_source"] | {"star_surface2_msun_pc2": star}
    prepared = work["prepared"] | {"source": source}
    work["field_calls"] += 1
    work["full_field_calls"] += 1
    return gravity_response(prepared, gas2=gas)


def directional_mode(work, star, gas):
    if not np.any(star) and not np.any(gas):
        return {key: np.zeros_like(work["axis_field"][key]) for key in ("phi2_kms2", "dphi2_kms2_kpc")}
    check_budget(work)
    work["field_calls"] += 1
    work["linear_field_calls"] += 1
    return linear_response(work["linear_prepared"], star, gas)


def fluid_solution(work, mode):
    field = work["axis_field"] | mode
    background = make_background(work["source"], field, work["settings"])
    solved = solve_response(background, work["settings"])
    if not solved["success"]:
        raise RuntimeError("Linear fluid solve failed: "+solved["reason"])
    return solved


def density_vector(work, solved):
    radius = work["source"]["radius_kpc"][work["inside"]]
    return pack(amplitudes(radius, solved)["S"])


def gas_density(work, vector):
    density = work["zero"].copy()
    density[work["inside"]] = work["source"]["gas_hi_surface0_msun_pc2"][work["inside"]]*unpack(vector)
    return density


def initialize(work):
    work["prepared"] = prepare_background(work["axis_source"], work["options"]["gravity"])
    work["linear_prepared"] = prepare_linear(work["prepared"])
    work["axis_field"] = gravity_call(work, work["zero"], work["zero"])
    work["star_mode"] = directional_mode(work, work["source"]["star_surface2_msun_pc2"], work["zero"])
    return density_vector(work, fluid_solution(work, work["star_mode"]))


def matrix_vector(vector, work):
    work["operator_calls"] += 1
    mode = directional_mode(work, work["zero"], gas_density(work, vector))
    return vector-density_vector(work, fluid_solution(work, mode))


def krylov_solution(work, right):
    size, options = len(right), work["options"]
    operator = LinearOperator((size, size), matvec=lambda vector: matrix_vector(vector, work), dtype=float)
    info = 1
    for _ in range(options["cycles"]):
        candidate, info = gmres(operator, right, x0=work["candidate"], rtol=.05*options["relative_tolerance"],
                                atol=0., restart=options["restart"], maxiter=1,
                                callback=work["history"].append, callback_type="pr_norm")
        work["candidate"] = candidate
        if info == 0:
            break
    return work["candidate"], info


def original_residual(work, vector):
    gas = directional_mode(work, work["zero"], gas_density(work, vector))
    mode = {key: gas[key]+work["star_mode"][key] for key in gas}
    solved = fluid_solution(work, mode)
    target, current = unpack(density_vector(work, solved)), unpack(vector)
    difference = target-current
    scale = max(float(np.max(abs(target))), float(np.max(abs(current))), 1e-12)
    residual = {"relative_max_density_residual": float(np.max(abs(difference))/scale),
                "absolute_surface_fraction_residual": float(np.max(abs(difference)))}
    return solved, mode, residual


def result_record(work, solved, mode, details):
    report = response_diagnostics(solved)
    linear = details["gmres_info"] == 0 and details["relative_max_density_residual"] < work["options"]["relative_tolerance"]
    converged = linear and report["valid_linear_response"]
    return {"converged": converged, "linear_system_converged": linear,
            "reason": "verified_linear_closure" if converged else "linear_closure_or_validity_gate_failed",
            "history": work["history"], "field_calls": work["field_calls"], "operator_calls": work["operator_calls"],
            "runtime_seconds": perf_counter()-work["started"], "density_residual": details, "diagnostics": report,
            "gmres_l2_relative_tolerance": .05*work["options"]["relative_tolerance"],
            "options": work["options"], "full_field_calls": work["full_field_calls"], "linear_field_calls": work["linear_field_calls"], "gravity_settings": work["prepared"]["options"],
            "gas2": gas_density(work, work["candidate"]), "solved": solved,
            "linear_field": work["axis_field"] | mode, "workspace": work,
            "scope": "Fixed axisymmetric equilibrium; analytic action derivative; finite-annulus linear closure, before full-action verification."}


def solve_coupling(source, settings, options=None):
    work = workspace(source, settings, options)
    try:
        right = initialize(work)
        vector, info = krylov_solution(work, right)
        solved, mode, residual = original_residual(work, vector)
        return result_record(work, solved, mode, residual | {"gmres_info": int(info)})
    except (TimeoutError, RuntimeError, ValueError) as error:
        return {"converged": False, "linear_system_converged": False, "reason": str(error),
                "history": work["history"], "field_calls": work["field_calls"], "operator_calls": work["operator_calls"],
                "runtime_seconds": perf_counter()-work["started"], "workspace": work,
                "options": work["options"], "full_field_calls": work["full_field_calls"], "linear_field_calls": work["linear_field_calls"],
                "scope": "Numerical failure or time limit is not proof that a coupled solution does not exist."}


def scaled_solution(result, factor):
    solved, field = result["solved"], result["linear_field"]
    background = solved["background"] | {"phi": CubicSpline(field["radius_kpc"], factor*field["phi2_kms2"])}
    return solved | {"background": background, "solution": lambda radius, derivative=0: factor*solved["solution"](radius, derivative)}


def full_force_remainder(solved, field):
    settings, background = solved["settings"], solved["background"]
    radius = np.linspace(settings["inner_kpc"], settings["outer_kpc"], 4001)
    radial, tangent, continuity = nonlinear_equations(radius, solved)
    phase = np.exp(2j*np.arange(radial.shape[1])*2*np.pi/radial.shape[1])
    values = {key: CubicSpline(field["radius_kpc"], field[key])(radius)
              for key in ("g0_kms2_kpc", "phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc")}
    radial += (values["g0_kms2_kpc"]-background["force"](radius))[:, None]
    radial += np.real((values["dphi2_kms2_kpc"]-background["phi"](radius, 1))[:, None]*phase)
    radial += np.real(values["dphi4_kms2_kpc"][:, None]*phase**2)
    tangent += np.real(2j*(values["phi2_kms2"]-background["phi"](radius))[:, None]*phase)/radius[:, None]
    tangent += np.real(4j*values["phi4_kms2"][:, None]*phase**2)/radius[:, None]
    omega = amplitudes(radius, solved)["v0"]/radius
    return {"max_euler_remainder_over_full_monopole_force": float(np.max(np.hypot(radial, tangent)/abs(values["g0_kms2_kpc"][:, None]))),
            "max_continuity_remainder_over_omega": float(np.max(abs(continuity)/omega[:, None])),
            "scope": "Original linear candidate evaluated against its full nonlinear action field, including m4; no replacement fluid fit."}


def closure_record(current, target, surface):
    difference = target-current
    scale = max(float(np.max(abs(current))), float(np.max(abs(target))), 1e-12)
    residual = float(np.max(abs(difference))/scale)
    return {"available": True, "relative_max_density_fixedpoint_residual": residual,
            "absolute_surface_fraction_residual": float(np.max(abs(difference))),
            "maximum_absolute_surface_density_difference_msun_pc2": float(np.max(abs(surface*difference))),
            "relative_tolerance": CRITERIA["feedback_relative_tolerance"],
            "passes": residual < CRITERIA["feedback_relative_tolerance"],
            "scope": "Diagnostic fluid target for the full nonlinear action field; the original candidate is retained."}


def full_density_closure(result, factor, field):
    work = result["workspace"]
    source, inside = work["source"], work["inside"]
    solved = solve_response(make_background(source, field, work["settings"]), work["settings"])
    if not solved["success"]:
        return {"available": False, "passes": False, "reason": solved["reason"]}
    surface = source["gas_hi_surface0_msun_pc2"][inside]
    current = factor*result["gas2"][inside]/surface
    target = amplitudes(source["radius_kpc"][inside], solved)["S"]
    return closure_record(current, target, surface)


def assessment_record(result, factor, solved, field, report):
    remainder = full_force_remainder(solved, field)
    valid = report["valid_linear_response"] and remainder["max_euler_remainder_over_full_monopole_force"] <= CRITERIA["max_nonlinear_force_fraction"]
    valid &= remainder["max_continuity_remainder_over_omega"] <= CRITERIA["max_nonlinear_continuity_fraction"]
    closure = full_density_closure(result, factor, field)
    return {"assessed": True, "passes_full_field_remainder": bool(valid),
            "passes_full_verification": bool(valid and closure["passes"]), "factor": factor, "diagnostics": report,
            "full_action_remainder": remainder, "full_density_closure": closure,
            "potential_harmonics": potential_harmonic_check(field), "field": field, "solved": solved, "source": result["workspace"]["source"]}


def assess_strength(result, factor=1., gravity_settings=None):
    if not result.get("linear_system_converged", False):
        return {"assessed": False, "passes_full_verification": False, "reason": "linear_closure_not_verified"}
    source, solved = result["workspace"]["source"], scaled_solution(result, factor)
    source = source | {"star_surface2_msun_pc2": factor*source["star_surface2_msun_pc2"], "gas_surface2_msun_pc2": factor*result["gas2"]}
    report = response_diagnostics(solved)
    if not report["whole_domain"]["positive_density"]:
        return {"assessed": False, "passes_full_verification": False, "factor": factor, "reason": "linear_candidate_negative_density", "diagnostics": report}
    try:
        field = solve_gravity(source, gravity_settings)
    except ValueError as error:
        return {"assessed": False, "passes_full_verification": False, "factor": factor, "reason": str(error), "diagnostics": report}
    assessment = assessment_record(result, factor, solved, field, report)
    return assessment | {"source": source}
