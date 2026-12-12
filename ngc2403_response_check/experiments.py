"""Prespecified source, boundary and fluid sensitivities, never velocity tuning."""
import numpy as np

from ngc2403_gravity_response import load_source, solve_gravity
from ngc2403_response_check.background import make_background
from ngc2403_response_check.config import BASE, GRAVITY_GRID, OUTPUT, scenario_settings
from ngc2403_response_check.feedback import close_gas_gravity
from ngc2403_response_check.reporting import boundary_comparison, save_field, save_solution
from ngc2403_response_check.solver import solve_response
from ngc2403_response_check.validity import potential_harmonic_check, response_diagnostics


def scaled_source(source, strength):
    return source | {"star_surface2_msun_pc2": strength*source["star_surface2_msun_pc2"]}


def fluid_case(source, field, settings, name):
    solved = solve_response(make_background(source, field, settings), settings)
    report = response_diagnostics(solved)
    save_solution(name, solved)
    print(name, report["success"], report.get("whole_domain", {}).get("max_density_fraction"), flush=True)
    return solved, report


def full_source_cases(source, field):
    cases = {name: fluid_case(source, field, settings, "full_"+name) for name, settings in scenario_settings().items()}
    report = {name: value[1] for name, value in cases.items()}
    changes = {name: boundary_comparison(cases["primary"][0], cases[name][0])
               for name in ("velocity_edges", "expanded_domain", "contracted_domain")}
    return cases, {"cases": report, "boundary_changes": changes, "potential": potential_harmonic_check(field)}


def strength_cases(source):
    cases, reports = {}, {}
    for strength in (0., .01, .05, .1, .25):
        name = "strength_"+str(strength).replace(".", "p")
        selected = scaled_source(source, strength)
        field = solve_gravity(selected, GRAVITY_GRID)
        solved, report = fluid_case(selected, field, BASE, name)
        cases[name] = (selected, field, solved)
        reports[name] = {"stellar_m2_strength": strength, "fluid": report, "potential": potential_harmonic_check(field)}
        save_field(name+"_potential", field)
    return cases, reports


def weak_boundary_cases(case):
    source, field, reference = case
    output = {}
    for name in ("velocity_edges", "expanded_domain", "contracted_domain"):
        solved, report = fluid_case(source, field, scenario_settings()[name], "weak_"+name)
        output[name] = {"fluid": report, "change": boundary_comparison(reference, solved)}
    return output


def image_source_cases():
    output = {}
    for name in ("larger_foreground_mask", "sky_plane", "dust_bright_veto", "inclination63"):
        source = load_source("source_profiles_"+name+".csv")
        field = solve_gravity(source, GRAVITY_GRID)
        solved, report = fluid_case(source, field, BASE, "image_"+name)
        output[name] = {"fluid": report, "potential": potential_harmonic_check(field)}
    return output


def feedback_case(source):
    result = close_gas_gravity(source, BASE, GRAVITY_GRID)
    save_solution("weak_feedback", result["solved"])
    save_field("weak_feedback_potential", result["potential"])
    np.savez_compressed(OUTPUT/"weak_feedback_source.npz", radius_kpc=source["radius_kpc"], gas2=result["gas2"])
    return result, {key: result[key] for key in ("converged", "reason", "history", "diagnostics")}


def solver_convergence(source, field, reference):
    settings = BASE | {"nodes": 1601, "tolerance": 1e-8}
    solved, report = fluid_case(source, field, settings, "solver_refined")
    return {"fluid": report, "change": boundary_comparison(reference, solved)}
