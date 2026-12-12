"""Record matched three-grid evolution and the independent Cowling diagnosis."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from ngc2403_evolution_check.config import KMS_KPC_TO_MYR, OUTPUT
from ngc2403_evolution_check.quadrature_summary import read_json, regions, validate_comparison_inputs
from ngc2403_evolution_check.refinement_summary import load_case
from ngc2403_evolution_check.run import PATTERNS, load_kernel

MODE = Path(__file__).resolve().parents[1]/"ngc2403_mode_check/results"


def artifact(name):
    path = OUTPUT/(name+".json")
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def kernel_record(nodes, stage):
    name = "kernel_n"+str(nodes)+"_outer12p0_"+stage
    arrays, report = load_kernel(name)
    return {"name": name, "arrays": arrays, "report": report}


def previous_stage_change(nodes, pattern):
    before, after = [load_case(kernel_record(nodes, stage), pattern) for stage in ("quadrature", "refined")]
    validate_comparison_inputs(before["name"], after["name"], False)
    return {"regions": regions(before["trajectory"], after["trajectory"]),
            "inputs": {key: item["metadata"] | {"name": item["name"]}
                       for key, item in (("before", before), ("after", after))}}


def passing_horizons(rows):
    return [row["through_myr"] for row in rows if row["passes_weak_control_target"]]


def case_record(report, pattern):
    spatial = report["new_fluid_spatial_comparison"][pattern]
    shared = report["exact_shared_node_comparison"][pattern]
    last = spatial["whole_domain"][-1]
    selected = spatial["selected_region"][-1]
    return {"whole_density_relative_difference_through300Myr": last["relative_difference_over_fine_peak"]["S"],
            "whole_maximum_velocity_difference_kms_through300Myr": max(last["maximum_difference"][key] for key in ("U", "V")),
            "selected_density_relative_difference_through300Myr": selected["relative_difference_over_fine_peak"]["S"],
            "passing_horizons_myr": {name: passing_horizons(rows) for name, rows in spatial.items()},
            "whole_shared_node_density_error_peak": shared["whole_domain"][-1]["maximum_locations"]["S"],
            "time_step_refinement": {key: report["inputs"][pattern][key]["time_step_refinement"] for key in ("coarse", "fine")}}


def pair_record(name):
    report = read_json(name)
    return {"node_pair": report["node_pair"], "all_whole_domain_targets_pass": report["all_whole_domain_targets_pass"],
            "cases": {pattern: case_record(report, pattern) for pattern in PATTERNS}, "artifact": artifact(name)}


def controls_record():
    report = read_json("resolution513_controls")
    return {"passes_requested_controls": report["passes_requested_controls"],
            "candidate": report["accepted_candidate"], "targets": report["prespecified_targets"],
            "comparisons": {key: value["maximum_relative_difference"] for key, value in report["comparisons"].items()},
            "all_direction_operator_convergence_established": False, "artifact": artifact("resolution513_controls")}


def cowling_case(comparisons):
    rows = {name: value["whole_domain"]["original_gate_unchanged"] for name, value in comparisons.items()}
    last = comparisons["300"]
    return {"whole_passing_horizons_myr": passing_horizons(list(rows.values())),
            "whole_density_relative_errors": {name: row["relative_difference_over_fine_peak"]["S"] for name, row in rows.items()},
            "whole_maximum_velocity_difference_kms_through300Myr": max(rows["300"]["maximum_difference"][key] for key in ("U", "V")),
            "selected_density_relative_error_through300Myr": last["selected_region"]["original_gate_unchanged"]["relative_difference_over_fine_peak"]["S"],
            "shared_node_density_through300Myr": last["whole_domain"]["methods"]["shared_nodes"]}


def cowling_record():
    report = read_json("cowling_refinement")
    if report["status"] != "completed_Cowling_numerical_control" or not report["implementation_unchanged_during_run"]:
        raise ValueError("Cowling diagnosis must be complete and use unchanged equations")
    return {"nodes": report["nodes"], "cases": {pattern: {pair: cowling_case(rows) for pair, rows in cases.items()}
            for pattern, cases in report["spatial_comparisons"].items()}, "artifact": artifact("cowling_refinement"),
            "interpretation": "The coarse-grid inner error persists when J[S]=0; perturbed gas self-gravity is therefore not necessary to produce that error. Cowling refinement isolates fluid/forcing/boundary discretization but cannot certify the fully coupled trajectory or the physical boundary.",
            "acoustic_travel_time_inner_edge_to2kpc_myr": 1.5/(10*KMS_KPC_TO_MYR),
            "travel_time_scope": "1.5 kpc divided by 10 km/s. This scale can contextualize later propagation into the selected region, but is not a proof of the error mechanism or a travel-time bound for the instantaneous full gravity coupling."}


def boundary_record():
    report = read_json("cowling_boundary")
    if report["status"] != "completed_Cowling_boundary_control" or not report["implementation_unchanged_during_run"]:
        raise ValueError("Boundary sensitivity must use a completed unchanged implementation")
    return {"inner_radii_kpc": [.5, report["settings"]["inner_kpc"]], "region_kpc": [2., 4.5],
            "grid_pairs": report["grid_pairs"], "cases": report["boundary_sensitivity"],
            "local_controls_all_pass": all(row["local_controls_pass"] for case in report["boundary_sensitivity"].values() for row in case.values()),
            "artifact": artifact("cowling_boundary"), "scope": report["scope"]}


def pending_work(passed):
    numerical = "Audit continuum residual and boundary-condition sensitivity on the accepted finite-time grid." if passed else "Resolve the remaining fluid boundary/propagation error before interpreting the full annulus as numerically converged."
    return [{"task": "Implement and verify the same-action three-dimensional gas-height receiving projection before promoting a planar gravity model.",
             "condition": "The chain-rule audit and independent Newtonian height controls provide the baseline. The GQ solver still needs gas-height averaged potential and cylindrical force, an adjoint source/receiver pairing, and joint rebuilding of background, stellar forcing and gas gravity. No posthoc matrix symmetrization."},
            {"task": numerical, "condition": "Keep the 2% density and 0.02 km/s targets and explicit boundaries. The converged Cowling boundary-location sensitivity must also be checked in the fully coupled model; grid convergence does not identify the physical boundary."},
            {"task": "Identify the physical stellar pattern and deprojection geometry from independent observations.",
             "condition": "Pattern speeds remain sensitivity parameters; the measured IRAC m2 may include geometry effects."},
            {"task": "Check vertical balance for the prescribed gas height.",
             "condition": "Even a consistent constrained height projection does not establish vertical hydrostatic or perturbation balance."},
            {"task": "Develop positive-density conservative nonlinear evolution with updated same-action gravity.",
             "condition": "The present 0.005-strength linear controls do not predict the measured-strength galaxy."}]


def update_plan(report):
    path = MODE/"plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    plan.update(status=report["status"], latest_report="../../ngc2403_evolution_check/results/refinement_stage_summary.json")
    plan["active_stage"] = {"status": "completed", "result": "Completed source/gravity controls, matched 129/257/513 full-gravity evolution and separate Cowling refinement.",
                            "Cowling_nodes": report["cowling_diagnosis"]["nodes"],
                            "whole_annulus_targets_pass": report["fluid_refinement"]["257_to513"]["all_whole_domain_targets_pass"]}
    plan["next_stage"] = report["next_stage"]
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    path = MODE/"stage_summary.json"
    previous = json.loads(path.read_text(encoding="utf-8"))
    previous["numerical_followup"] = {"report": plan["latest_report"], "status": report["status"], "primary_scheme": "SBP(4,2)"}
    path.write_text(json.dumps(previous, indent=2, ensure_ascii=False), encoding="utf-8")


def make_report():
    if not read_json("refinement_validation_manifest")["passes"]:
        raise ValueError("The saved-artifact audit must pass before publishing the stage summary")
    pairs = {"129_to257": pair_record("refined129_257_summary"), "257_to513": pair_record("refined257_513_summary")}
    names = ("cowling_refinement", "cowling_boundary", "physics_projection_audit", "Newtonian_projection_control",
             "three_grid_refinement", "refinement_validation_manifest")
    return {"status": "completed_513_node_boundary_refinement", "created_utc": datetime.now(timezone.utc).isoformat(),
            "primary_scheme": "SBP(4,2)", "physical_hypothesis_validated": False,
            "source_and_gravity_controls": controls_record(), "fluid_refinement": pairs, "cowling_diagnosis": cowling_record(),
            "boundary_sensitivity": boundary_record(), "projection_audit": artifact("physics_projection_audit"),
            "same_fluid_grid_previous_to_refined_gravity_change": {str(nodes): {pattern: previous_stage_change(nodes, pattern) for pattern in PATTERNS} for nodes in (129, 257)},
            "independent_diagnostics": {name: artifact(name) for name in names},
            "next_stage": pending_work(pairs["257_to513"]["all_whole_domain_targets_pass"]),
            "figure": "refinement_diagnostics.png", "Cowling_error_map": "cowling_error_localization.png",
            "scope": "Conditional 0.1 pc GQUMOND, prescribed vertical heights, fixed observed mass and shape, stellar strength 0.005, pressure S=0 boundaries and 300 Myr evolution. Gravity and source are shared exactly between nested fluid grids. Cowling removes only the gas perturbation gravity and is a separate diagnostic. Selected-direction gravity controls, finite-horizon fluid comparison and physical validity remain distinct."}


def run():
    report = make_report()
    path = OUTPUT/"refinement_stage_summary.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    update_plan(report)
    print(report["status"], report["fluid_refinement"]["257_to513"], flush=True)
    return report


if __name__ == "__main__":
    run()
