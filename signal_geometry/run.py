"""Predict first peaks on XXZ and inhomogeneous XX rings using the frozen protocol."""

import argparse
from pathlib import Path

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from . import analysis, figure, state_identity
from .acquisition import acquire, read
from .detector import PLAN
from .diagnostics import supplemental


def source_hashes(record):
    base = Path(__file__).resolve().parent
    other = ["geometry_prediction/reporting.py", "xxz_tomography/geometry/storage.py"]
    files = [*base.glob("*.py"), *(base.parent / name for name in other)]
    analysis_files = {p.relative_to(base.parent).as_posix(): digest(p) for p in sorted(files)}
    return {**record["input_sha256"], **analysis_files}


def summary(record, results, state):
    transport = results["transport"]
    identity = {k: values["within_tolerance_count"] for k, values in state.items() if k.endswith("harmonic")}
    return {
        "question": PLAN["question"], "cases": len(record["cases"]),
        "homogeneous": analysis.profile_summary(results["homogeneous"]),
        "first_harmonic": analysis.transfer(transport, 1),
        "second_harmonic": analysis.transfer(transport, 2),
        "projectors_within_tolerance": identity, "checks": analysis.checks(record),
        "metric": "На дальних точках обоих направлений RMSE делится на среднее наблюдаемое время. "
                  "Медиана и максимум берутся по полным сравнениям. Неполные остаются в общем числе.",
        "tolerance": PLAN["transport"]["relative_tolerance"],
        "limits": [PLAN["scope"], "Радиусы подбора и прогноза раздельны. При L=16 крайние пары имеют "
                   "общий узел, при L=18 калибровка использует две точки. Числа побед не задают вероятностей.",
                   "Зеркальный профиль отражается относительно узла 0. Индекс подтверждения пика в peaks.npz "
                   "относится к сетке выбранного шага. Сравнение по обрезанной записи сделано в основном режиме."],
        "input_sha256": source_hashes(record),
    }


def analyze(folder):
    record, arrays = read(folder)
    results = analysis.compare(record, arrays)
    state = state_identity.report(record["cases"])
    write_json(folder / "state.json", state)
    write_json(folder / "diagnostics.json", supplemental(results["transport_sites"]))
    results["sensitivity"] = list(analysis.sensitivity(results))
    for key, rows in results.items():
        table(folder / f"{key}.csv", rows)
    figure.save(folder / "forecast.png", results)
    report = summary(record, results, state)
    names = ["acquisition.json", "peaks.npz", "state.json", "diagnostics.json", "forecast.png"]
    names.extend(f"{key}.csv" for key in results)
    report["output_sha256"] = {name: digest(folder / name) for name in names}
    write_json(folder / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results"))
    parser.add_argument("--reuse-measurements", action="store_true", help="Verify and load recorded peaks")
    args = parser.parse_args()
    if not args.reuse_measurements:
        acquire(args.output)
    result = analyze(args.output)
    print("XXZ all pass:", result["homogeneous"]["interacting"]["all_pass"])
    print("XX all pass:", result["first_harmonic"]["all_pass"])
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
