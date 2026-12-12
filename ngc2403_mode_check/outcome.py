"""Evidence and remaining physical limits of the boundary/corotation stage."""
import json
from pathlib import Path

from ngc2403_mode_check.config import OUTPUT
from ngc2403_mode_check.reporting import write_json

EVOLUTION = Path(__file__).resolve().parents[1]/"ngc2403_evolution_check/results"
CONCLUSIONS = [
    "Сильный прежний отклик связан с почти самосогласованной стационарной модой выбранной конечной области. Это не доказательство временной неустойчивости газа или несостоятельности гравитации.",
    "Перенос математических границ заметно меняет отклик. Независимых наблюдательных оснований для S=0 на выбранных радиусах нет.",
    "Опубликованные оценки скорости узора предполагают коротацию внутри области. При этом измеренную почти постоянную фазу IRAC m2 нельзя автоматически отождествлять со спиральным узором: влияет геометрия раскрытия диска.",
    "Реализована временная задача для плотности и двух скоростей без деления на частоту коротации. Аналитические контроли и шаг времени проверены, но пространственная сходимость всей области на сетках129/257 не достигнута. Длительный расчёт300млнлет не принят как подтверждённый прогноз.",
    "Проверка узких базисных возмущений выявила недостаточное радиальное разрешение гравитационного ядра новой мелкой сетки газа. Хорошая сходимость поля для нескольких гладких состояний не гарантирует точность всего оператора. Требуется согласованное уточнение гравитационной и газовой дискретизации.",
    "Слабые расчёты и формальные продолжения не являются готовой моделью наблюдаемой галактики. Требуются физическая идентификация звёздной моды и нелинейная эволюция газа с обновлением гравитационного поля."
]


def read(name, directory=OUTPUT):
    return json.loads((directory/name).read_text(encoding="utf-8"))


def stationary_findings():
    report = read("stationary_omega0_angular.json")
    refined = read("stationary_omega0_angular_comparison.json")
    primary = read("stationary_omega0_arnoldi60.json")
    return {"nearest_feedback_mode": report["ritz_modes_nearest_one"][0],
            "forced_response": report["forced_response"], "nearest_pole": report["projected_nearest_pole"],
            "angular_refinement": refined, "relaxed_iteration": primary.get("largest_magnitude_ritz_check"),
            "boundary_controls": read("boundary_summary.json"),
            "interpretation": "A nearly self-consistent stationary finite-annulus direction explains the old amplified response. K eigenvalues describe spatial feedback, not temporal growth of physical gas."}


def observational_findings():
    report = read("observational_constraints.json")
    return {key: report[key] for key in ("scaling", "corotation_model_check", "source_identity", "radial_boundary_conclusions", "decision")}


def time_findings():
    names = ("static", "tw_sensitivity", "offset_sensitivity")
    reports = {name: read("evolution_n257_outer12p0_"+name+".json", EVOLUTION) for name in names}
    return {"controls": read("controls.json", EVOLUTION), "spatial_convergence": read("spatial_convergence.json", EVOLUTION),
            "global_galaxy_prediction_resolution_validated": False,
            "kernel_sampling_diagnostic": read("kernel_n257_outer12p0.json", EVOLUTION)["radial_sampling"],
            "cases": {name: {key: value[key] for key in ("settings", "pattern_kms_kpc", "corotation_brackets_kpc", "diagnostics", "time_step_refinement")} for name, value in reports.items()},
            "scope": "Full U,V,S linear initial-value equations are regular through corotation. The finite 50 Myr ramp and reflected boundaries are controlled assumptions, not observations. A weak control does not identify the measured stellar mode."}


def remaining_work():
    return [{"task": "Identify the physical stellar mode and geometry independently of the desired gas-velocity fit.",
             "reason": "The measured near-minor-axis m2 can partly reflect deprojection. Literature spiral speeds cannot automatically be assigned to that component."},
            {"task": "Resolve gravity quadrature on the gas basis and improve the fluid boundary discretization before accepting any time interval.",
             "reason": "Smooth snapshot gravity convergence does not establish all-direction kernel accuracy. Narrow outer-disk basis functions are finer than the current logarithmic gravity grid; spatial refinement also exposes gas-boundary errors."},
            {"task": "Use conservative nonlinear gas evolution with positive density and updated same-action gravity for the measured source.",
             "reason": "The present initial-value solver is linear; nonlinear monopole and higher fluid harmonics are not evolved."},
            {"task": "Recheck vertical balance and a consistent source/force projection, then compare physical HI emission only for admissible, resolved candidates.",
             "reason": "A finite-height source with a midplane receiver is not automatically an energy-conserving planar reduction of the 3D action. Prescribed thickness and uncertain morphology remain conditional."}]


def main():
    report = {"status": "completed_stationary_modes_and_linear_corotation_stage", "physical_hypothesis_validated": False, "conclusions_ru": CONCLUSIONS,
              "stationary": stationary_findings(), "observational": observational_findings(),
              "local_stability": read("local_stability.json"), "time_evolution": time_findings(),
              "next_stage": remaining_work(),
              "conclusion": "The old negative-density extrapolation is a limit of a particular stationary boundary problem. A resolved near-neutral stationary mode and unknown observed pattern identity prevent turning it into a gravity exclusion. Time evolution through corotation is now implemented, but a nonlinear observed-galaxy prediction is not established."}
    for name in ("full_gate_summary.json", "gravity_convergence.json", "source_edges.json", "ramp_sensitivity.json", "kernel_adjoint_diagnostic.json", "kernel_basis_validation.json"):
        if (EVOLUTION/name).exists():
            report[name.removesuffix(".json")] = read(name, EVOLUTION)
    write_json("stage_summary.json", report)
    write_json("plan.json", {"status": report["status"], "physical_hypothesis_validated": False,
                             "completed": ["observational_constraints", "stationary_boundary_series", "feedback_modes", "local_WKB_controls", "linear_time_evolution_through_corotation"],
                             "next_stage": remaining_work()})
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
