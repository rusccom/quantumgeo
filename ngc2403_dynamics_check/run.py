"""Reproduce the conditional dynamical-consistency calculations."""
import time

from ngc2403_dynamics_check.calculation import calculate, pattern_scan, radial_rows
from ngc2403_dynamics_check.checks import analytic_controls, derivative_check
from ngc2403_dynamics_check.inputs import interpolation_record, load_inputs, make_guide, make_profile
from ngc2403_dynamics_check.metrics import grid
from ngc2403_dynamics_check.reporting import summary, write_csv, write_json
from ngc2403_dynamics_check.scope import SCOPE
from ngc2403_dynamics_check.sensitivity import all_sensitivity


def cases(data, density):
    results, scans, radial, checks, sensitivities = {}, [], [], {}, {}
    for label, solution in data["solutions"].items():
        profile = make_profile(data, solution)
        bundle = calculate(profile, density, grid(profile))
        results[label] = bundle["summary"] | {"interpolation": interpolation_record(profile)}
        scans.extend(pattern_scan(label, bundle))
        radial.extend(radial_rows(label, bundle))
        checks[label] = derivative_check(profile, density, results[label]["pattern_minimum"]["omega_p_kms_kpc"])
        sensitivities[label] = all_sensitivity(data, solution, density)
        print(label, results[label]["pattern_minimum"], flush=True)
    write_csv("pattern_scan.csv", scans)
    write_csv("radial_diagnostics.csv", radial)
    return {"cases": results, "force_derivative_checks": checks, "sensitivity": sensitivities}


def run():
    started = time.perf_counter()
    data = load_inputs()
    density = make_guide(data)
    write_json("plan.json", {"status": "running", "scope": SCOPE, "source_hashes": data["source_hashes"]})
    profile = make_profile(data, data["solutions"]["point_cap5"])
    result = {"scope": SCOPE, "fixed_parameters": data["parameters"], "source_hashes": data["source_hashes"],
              "analytic_controls": analytic_controls(profile), "density_guide": {key: value for key, value in density.items() if key != "log_surface"}}
    result.update(cases(data, density))
    result["elapsed_seconds"] = time.perf_counter() - started
    write_json("results.json", result)
    write_json("summary.json", summary(result))
    write_json("plan.json", {"status": "completed", "scope": SCOPE, "source_hashes": data["source_hashes"]})
    print(summary(result), flush=True)


if __name__ == "__main__":
    run()
