"""Record the completed numerical correction and the remaining physical limits."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.run import PATTERNS

MODE = Path(__file__).resolve().parents[1]/"ngc2403_mode_check/results"


def read(name):
    return json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))


def comparison_maximum(comparison):
    return {key: max(case["regions"][area][key]["difference_over_refined_peak"]
                     for case in comparison["directions"].values() for area in ("whole", "selected"))
            for key in ("phi", "dphi")}


def numerical_controls():
    source = read("kernel_source_grid_fine_refinement")
    gravity = read("kernel_fine_source_gravity")
    return {"source_sampling": {name: comparison["group_summary"] for name, comparison in source["comparisons"].items()},
            "gravity": {name: {"maximum_relative_difference": comparison_maximum(comparison),
                               "passes_selected_directions": comparison["passes_requested_directions"]}
                        for name, comparison in gravity["comparisons"].items()},
            "SBP42_controls": read("controls_sbp42")["validation"],
            "all_direction_operator_norm_convergence_established": False}


def time_comparison():
    baseline, primary = read("quadrature_summary"), read("sbp42_summary")
    rows = {}
    for name in PATTERNS:
        before = baseline["new_fluid_spatial_comparison"][name]["whole_domain"][-1]
        after = primary["new_fluid_spatial_comparison"][name]["whole_domain"][-1]
        selected = primary["new_fluid_spatial_comparison"][name]["selected_region"]
        rows[name] = {"SBP21_relative_density_difference": before["relative_difference_over_fine_peak"]["S"],
                      "SBP42_relative_density_difference": after["relative_difference_over_fine_peak"]["S"],
                      "SBP42_maximum_velocity_difference_kms": max(after["maximum_difference"][key] for key in ("U", "V")),
                      "whole_annulus_passes_through300Myr": after["passes_weak_control_target"],
                      "selected_2_to4p5_kpc_passing_horizons_myr": [row["through_myr"] for row in selected if row["passes_weak_control_target"]]}
    changes = baseline["old_to_corrected_trajectory_change"]
    maximum = max(case["whole_domain"][-1]["relative_difference_over_fine_peak"]["S"] for cases in changes.values() for case in cases.values())
    return {"fluid_grid_nodes": [129, 257], "horizon_myr": 300., "cases": rows,
            "gravity_and_source_correction_maximum_relative_trajectory_density_change": maximum,
            "target": {"density_relative_difference": .02, "velocity_difference_kms": .02},
            "whole_annulus_convergence_established": primary["all_whole_domain_targets_pass"]}


def pending_work():
    return [{"task": "Resolve the inner gas-boundary region R=0.5..0.8 kpc with a 257-to-513 node reference and a consistent boundary/source reconstruction.",
             "condition": "Shared-node comparisons locate persistent errors near R=0.6796875 kpc, so interpolation alone does not fix them. Recheck source/gravity quadratures on the narrower basis first. Keep the 2% and 0.02 km/s targets; any local mesh mapping must retain the SBP energy identity."},
            {"task": "Identify the physical stellar pattern and deprojection geometry from independent observations.",
             "condition": "The measured near-minor-axis m2 need not be the literature spiral mode; pattern speeds remain sensitivity parameters."},
            {"task": "Check vertical balance and compatible finite-height source/force projections.",
             "condition": "Midplane receiving forces with a finite-height source do not by themselves establish a conservative planar gravity reduction."},
            {"task": "Develop positive-density conservative nonlinear evolution with updated same-action gravity.",
             "condition": "A measured-source galaxy prediction needs nonlinear monopole and higher fluid/potential harmonics; the present weak linear controls do not provide that prediction."}]


def artifact_references():
    names = ("quadrature_summary", "sbp42_summary", "kernel_source_grid_fine_refinement", "kernel_fine_source_gravity",
             "controls_sbp42", "boundary_sbp42_diagnostic", "operator_identity_controls",
             "spatial_error_localization", "numerical_validation_manifest")
    paths = [OUTPUT/(name+".json") for name in names]
    paths += [MODE.parent.parent/"ngc2403_gravity_response/results"/(name+".json") for name in
              ("radial_grid_validation", "mesh_tail_final_source", "thread_columns_benchmark")]
    return {path.stem: {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in paths if path.exists()}


def update_plan(report):
    path = MODE/"plan.json"
    previous = json.loads(path.read_text(encoding="utf-8"))
    plan = previous | {"status": report["status"], "physical_hypothesis_validated": False,
                       "latest_report": "../../ngc2403_evolution_check/results/resolution_stage_summary.json",
                       "primary_scheme": "SBP(4,2)", "next_stage": pending_work()}
    plan["active_stage"] = {"status": "completed", "result": "Numerical corrections and same-kernel scheme comparison completed; whole-annulus trajectory targets remain unmet."}
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    historical = MODE/"stage_summary.json"
    if historical.exists():
        saved = json.loads(historical.read_text(encoding="utf-8"))
        saved["numerical_followup"] = {"report": plan["latest_report"], "status": report["status"], "primary_scheme": "SBP(4,2)"}
        historical.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    kernel = read("kernel_n257_outer12p0_quadrature")
    report = {"status": "completed_gravity_source_and_SBP42_correction", "created_utc": datetime.now(timezone.utc).isoformat(),
              "physical_hypothesis_validated": False, "primary_gravity_options": kernel["gravity"],
              "source_sampling_kpc": kernel["settings"]["source_spacing_kpc"], "derived_source_sha256": kernel["derived_source_sha256"],
              "observed_source_sha256": kernel["source_sha256"], "source_metadata_sha256": kernel["metadata_sha256"],
              "numerical_controls": numerical_controls(), "time_evolution": time_comparison(),
              "spatial_error_localization": read("spatial_error_localization"),
              "kernel_change": read("quadrature_summary")["kernels"], "next_stage": pending_work(),
              "conclusions_ru": ["Исправлены радиальная квадратура гравитации и разрешение представления газового источника.",
                                 "Единственная рабочая схема газа теперь SBP(4,2); аналитические проверки пройдены.",
                                 "На горизонте 300 млн лет расхождение плотности между сетками уменьшилось, но для всего кольца остаётся выше порога 2%.",
                                 "Согласие отдельных участков и слабых линейных возмущений не устанавливает физическую достоверность модели галактики."],
              "artifacts": artifact_references(), "figure": "quadrature_diagnostics.png",
              "scope": "Conditional .1pc GQUMOND control with fixed observed mass/shape inputs, .005 stellar strength, prescribed heights and pressure boundaries. No fit or new observations; no nonlinear galaxy validation."}
    (OUTPUT/"resolution_stage_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    update_plan(report)
    print(report["status"], report["time_evolution"]["cases"], flush=True)


if __name__ == "__main__":
    main()
