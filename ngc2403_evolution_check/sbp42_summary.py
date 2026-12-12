"""Isolate the fluid derivative change on the corrected common gravity kernel."""
import json

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.dynamics import unpack_state
from ngc2403_evolution_check.quadrature_summary import (
    load_arrays, read_json, regions, validate_comparison_inputs, validate_evolution_record)
from ngc2403_evolution_check.run import PATTERNS


def case_name(nodes, pattern):
    return f"evolution_n{nodes}_outer12p0_quadrature_{pattern}_sbp42"


def trajectory(nodes, pattern, primary):
    name = case_name(nodes, pattern)
    name = name if primary else name.removesuffix("_sbp42")
    arrays, report = load_arrays(name), read_json(name)
    validate_evolution_record(name, arrays, report, "SBP(4,2)" if primary else "SBP(2,1)")
    if report["pattern_kms_kpc"] != PATTERNS[pattern] or report["settings"]["nodes"] != nodes:
        raise ValueError("Trajectory name differs from its pattern or node count")
    radius = arrays["radius"]
    return radius, arrays["time_myr"], unpack_state(arrays["states"], len(radius))


def trajectory_metadata(nodes, pattern):
    report = read_json(case_name(nodes, pattern))
    keys = ("settings", "fluid_scheme", "pattern_kms_kpc", "diagnostics", "time_step_refinement")
    return {key: report[key] for key in keys}


def annotate(spatial):
    for nodes in (129, 257):
        for pattern, comparison in spatial.items():
            name = case_name(nodes, pattern)
            report = read_json(name)
            report["spatial_refinement_artifact"] = "sbp42_summary.json"
            report["whole_annulus_spatial_targets_pass"] = all(row["passes_weak_control_target"] for row in comparison["whole_domain"])
            report["spatial_refinement_scope"] = "Fixed physical inputs and boundary condition; no phase alignment or amplitude rescaling. Finite-resolution comparisons do not validate the full nonlinear observed galaxy."
            (OUTPUT/(name+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def spatial_comparison(pattern):
    validate_comparison_inputs(case_name(129, pattern), case_name(257, pattern), True)
    return regions(trajectory(129, pattern, True), trajectory(257, pattern, True))


def method_change(nodes, pattern):
    name = case_name(nodes, pattern)
    validate_comparison_inputs(name.removesuffix("_sbp42"), name, True)
    return regions(trajectory(nodes, pattern, False), trajectory(nodes, pattern, True))


def main():
    spatial = {name: spatial_comparison(name) for name in PATTERNS}
    changes = {str(nodes): {name: method_change(nodes, name) for name in PATTERNS}
               for nodes in (129, 257)}
    report = {"status": "completed_same_kernel_SBP42_comparison", "primary_scheme": "SBP(4,2)",
              "new_fluid_spatial_comparison": spatial, "SBP21_to_SBP42_trajectory_change": changes,
              "cases": {str(nodes): {name: trajectory_metadata(nodes, name) for name in PATTERNS} for nodes in (129, 257)},
              "all_whole_domain_targets_pass": all(row["passes_weak_control_target"] for case in spatial.values() for row in case["whole_domain"]),
              "physical_hypothesis_validated": False,
              "scope": "Only the paired radial gradient and conservative divergence are changed to one diagonal-norm SBP(4,2) operator. Same gravity kernels, source interpolant, forcing, time horizons, and S=0 pressure boundaries. No damping or mode filtering.",
              "limits": "Natural-cubic reconstruction imposes zero endpoint curvature in the continuous representative; its boundary derivative error remains separate from SBP accuracy. Selected-direction gravity/source controls are not a whole-operator norm proof. Vertical reduction and observed pattern identity remain conditional.",
              "controls_file": "controls_sbp42.json", "gravity_correction_file": "quadrature_summary.json"}
    (OUTPUT/"sbp42_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    annotate(spatial)
    print({name: value["whole_domain"][-1] for name, value in spatial.items()}, flush=True)


if __name__ == "__main__":
    main()
