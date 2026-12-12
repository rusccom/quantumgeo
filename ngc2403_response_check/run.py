"""Run the source-to-gas applicability stage with explicit stop conditions."""
import hashlib

from ngc2403_gravity_response import load_source, solve_gravity
from ngc2403_gravity_response.inputs import SOURCE
from ngc2403_response_check.config import CRITERIA, GRAVITY_GRID, OUTPUT, SCOPE
from ngc2403_response_check.controls import analytic_controls
from ngc2403_response_check.experiments import full_source_cases, strength_cases, weak_boundary_cases, image_source_cases, feedback_case, solver_convergence
from ngc2403_response_check.reporting import save_field, write_json


def execute():
    OUTPUT.mkdir(exist_ok=True)
    source = load_source()
    controls = analytic_controls()
    if not all(case["within_target"] for case in controls.values()):
        raise RuntimeError("An exact physical control failed")
    field = solve_gravity(source, GRAVITY_GRID)
    full, report = full_source_cases(source, field)
    save_field("full_potential", field)
    strengths, weak = strength_cases(source)
    closure, closure_report = feedback_case(strengths["strength_0p05"][0])
    return {"scope": SCOPE, "criteria": CRITERIA, "gravity_grid": GRAVITY_GRID, "source_sha256": hashlib.sha256((SOURCE/"source_profiles.csv").read_bytes()).hexdigest(),
            "analytic_controls": controls, "full_source": report, "strength_controls": weak,
            "weak_boundary_controls": weak_boundary_cases(strengths["strength_0p05"]),
            "image_source_sensitivities": image_source_cases(), "weak_gas_feedback": closure_report,
            "solver_refinement": solver_convergence(source, field, full["primary"][0])}


def main():
    write_json("plan.json", {"status": "running", "steps": ["independent_mass_source", "single_action_gravity", "fluid_validity_and_feedback", "physical_HI_forward_when_valid", "convergence_and_conclusions"]})
    report = execute()
    write_json("response_summary.json", report)
    print("Saved response_summary.json", flush=True)


if __name__ == "__main__":
    main()
