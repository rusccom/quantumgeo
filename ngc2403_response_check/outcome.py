"""Scientific decision record: distinguish validated numerics from a galaxy fit."""
import json
from datetime import datetime, timezone
from pathlib import Path

from ngc2403_response_check.config import OUTPUT, SCOPE
from ngc2403_response_check.reporting import write_json

ROOT = Path(__file__).resolve().parents[1]


def read_report(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def evidence():
    paths = {"source": "ngc2403_source_check/results/validation.json",
             "gravity": "ngc2403_gravity_response/results/results.json",
             "response": "ngc2403_response_check/results/response_summary.json",
             "coupling": "ngc2403_response_check/results/resolved_coupling.json",
             "coupling_formal": "ngc2403_response_check/results/analytic_coupling_l768.json",
             "coupling_numerics": "ngc2403_response_check/results/resolved_numerics.json",
             "derivative": "ngc2403_gravity_response/results/linear_derivative_validation.json",
             "quadrature": "ngc2403_response_check/results/forward_quadrature_validation.json"}
    return {key: read_report(path) for key, path in paths.items()}


def physical_findings(data):
    coupling = data["coupling"]
    measured, weak = coupling["measured_strength"]["diagnostics"], coupling["weak"]
    cases = data["response"]["full_source"]["cases"]
    return {"measured_strength_cowling_invalid_count": sum(not case["valid_linear_response"] for case in cases.values()),
            "measured_strength_cowling_case_count": len(cases),
            "coupled_linear_relative_density_residual": coupling["formal_linear_density_residual"]["relative_max_density_residual"],
            "weak_stellar_m2_strength": coupling["weak_stellar_m2_strength"],
            "weak_response_resolution_validated": data["coupling_numerics"]["weak_control_pass"],
            "formal_strength005_max_density_fraction": data["coupling_formal"]["diagnostics"]["whole_domain"]["max_density_fraction"],
            "measured_strength_linear_extrapolation_max_density_fraction": measured["whole_domain"]["max_density_fraction"],
            "weak_max_density_fraction": weak["diagnostics"]["whole_domain"]["max_density_fraction"],
            "weak_full_field_remainder": weak["full_action_remainder"], "weak_full_action_density_closure": weak["full_density_closure"],
            "scope": "Fixed geometry, Omega_p=0, finite0.5-12kpc annulus with S=0 edges. Full-strength continuation is a formal inadmissible extrapolation, not a physical velocity prediction. Weak0.005 is an artificial linear control. Full-field closure still uses a linear fluid BVP; small full-equation remainders do not establish an exact nonlinear Euler solution, uniqueness or dynamical stability."}


def numerical_findings(data):
    gravity, response = data["gravity"], data["response"]
    return {"fluid_exact_controls_count": len(response["analytic_controls"]),
            "fluid_exact_controls_all_pass": all(value["within_target"] for value in response["analytic_controls"].values()),
            "gravity_analytic_all_pass": all(value["within_target"] for value in gravity["mathematical"]["analytic"]["results"]),
            "gravity_axisymmetric_control_pass": gravity["mathematical"]["axisymmetric"]["within_target"],
            "gravity_grid_checks_count": len(gravity["convergence"]),
            "gravity_grid_checks_all_pass": all(value["within_local_target"] for value in gravity["convergence"]),
            "analytic_action_derivative_all_pass": all(row["passes_1e_minus6"] for row in data["derivative"]["records"]),
            "weak_coupled_resolution_pass": data["coupling_numerics"]["weak_control_pass"],
            "coupling_resolution_file": "resolved_numerics.json",
            "forward_quadrature_file": "forward_quadrature_validation.json",
            "scope": "Specific published control and convergence targets, not a general code-correctness or physical-stability theorem."}


def observed_controls():
    names = ("axisymmetric_control", "weak_cowling_control", "resolved_weak_control")
    output = {}
    for name in names:
        report = read_report("ngc2403_response_check/results/"+name+".json")
        output[name] = {"stellar_m2_strength": report["stellar_m2_strength"], "comparison": report["comparison"], "scope": report["scope"]}
    return output


def next_stage():
    return [{"priority": 1, "task_ru": "На разрешённом операторе проверить физические граничные условия, скорость узора и влияние собственных мод; не выбирать их по улучшению одной кривой скоростей.", "reason": "The resolved coupled branch is conditional on imposed finite-annulus density boundaries and a static perturbation."},
            {"priority": 2, "task_ru": "Для измеренного источника перейти к нелинейной консервативной эволюции положительной плотности газа; проверить массу, импульс, ударные волны и разрешение.", "reason": "The measured-strength linear extrapolations are inadmissible."},
            {"priority": 3, "task_ru": "На каждом шаге вычислять потенциал из текущей массы тем же GQUMOND-действием; проверить точность поля и обратной связи отдельно от сходимости газового решателя.", "reason": "A small force residual is not a closed mass-to-potential-to-density fixed point."},
            {"priority": 4, "task_ru": "Проверить связанные решения при других границах, геометрии и скорости узора; отдельно проверить вертикальное равновесие и калибровку звёздной массы.", "reason": "Current solutions are conditional finite-annulus controls; imaging shape does not determine pattern speed."},
            {"priority": 5, "task_ru": "Только для численно проверенных и физически допустимых решений сравнивать скорость, яркость и форму тех же HI-спектров с учётом коррелированного шума.", "reason": "Weak artificial controls and failed-grid illustrations are not fits to the measured-strength galaxy."}]


def conclusions_ru(findings):
    return ["Реализована проверяемая цепочка: форма звёздной массы по изображению → единое GQUMOND-поле → давление и самогравитация газа → физическая HI-эмиссия.",
            "Радиальная нормировка массы остаётся выбранной SPARC-моделью; независимым от скоростей источником служит измеренная относительная неосесимметричная форма IRAC1.",
            "Выявлена и устранена ложная сходимость: грубое угловое разложение занижало самогравитирующий отклик. Аналитическая производная действия проверена независимо, после чего выполнены угловое, радиальное и плотностное уточнения.",
            f"У слабого искусственного контроля strength={findings['weak_stellar_m2_strength']} относительная невязка линейного замыкания {findings['coupled_linear_relative_density_residual']:.6g}, замыкания через полное поле {findings['weak_full_action_density_closure']['relative_max_density_fixedpoint_residual']:.6g}.",
            f"В выбранной стационарной постановке даже 5% измеренной звёздной неоднородности дают max|S|={findings['formal_strength005_max_density_fraction']:.3f}, то есть отрицательную плотность при некоторых углах. Эта ветвь не даёт допустимого прогноза для измеренного источника.",
            "Слабый контроль проверяет метод, но не является моделью наблюдаемой галактики. Старый грубый связанный расчёт и его спектры сохранены только как отклонённые диагностические артефакты; подтверждённого нелинейного газового решения нет.",
            "Это ограничение выбранного приближения и постановки, а не опровержение GQUMOND и не подтверждение исходной квантово-гравитационной гипотезы."]


def main():
    data = evidence()
    findings = physical_findings(data)
    report = {"status": "completed_linear_applicability_stage", "created_utc": datetime.now(timezone.utc).isoformat(),
              "physical_hypothesis_validated": False, "source_sha256": data["coupling"]["source_sha256"],
              "conclusions_ru": conclusions_ru(findings), "physical_findings": findings,
              "numerical_findings": numerical_findings(data), "observational_controls": observed_controls(),
              "scope": SCOPE, "next_stage": next_stage(), "plots": ["angular_convergence.png", "stage_diagnostics.png", "response_diagnostics.png"],
              "superseded_diagnostics": {"linear_coupling.json": "Coarse operator; failed refinement, superseded by analytic angular series.", "weak_coupled_control.json": "Illustration only, failed spatial refinement."}}
    write_json("stage_summary.json", report)
    write_json("plan.json", {"status": report["status"], "steps_completed": ["independent_mass_shape", "single_action_gravity", "linear_fluid_validity", "direct_linear_selfgravity", "physical_HI_controls", "numerical_and_physical_limits"],
                             "adjustments": ["Replace failed relaxed iteration with a direct linear solve.", "Replace runtime finite differences with a verified analytic action derivative and resolve the angular gas response.", "Separate algebraic convergence, spatial convergence, force remainder and density closure.", "Use verified Gaussian beam quadrature for physical HI integration."],
                             "physical_hypothesis_validated": False, "next_stage": report["next_stage"]})
    print(json.dumps({"status": report["status"], "report": "stage_summary.json"}))


if __name__ == "__main__":
    main()
