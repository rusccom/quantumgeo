"""Persist portable provenance, primary scores and all threshold combinations."""

import csv
import hashlib
import io
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import scipy

from xxz_tomography.geometry.storage import atomic_write, write_json

from .dispersion import argument
from .figure import save_figure
from .measurements import PLAN


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    base = Path(__file__).resolve().parent
    original = base.parent / "xxz_tomography"
    files = [*base.glob("*.py"), base / "protocol.json", original / "xxz.py", original / "tomography.py"]
    names = ("arrival", "entropy", "free_ring", "settings", "storage", "validation")
    files.extend(original / "geometry" / f"{name}.py" for name in names)
    return {f.relative_to(base.parent).as_posix(): digest(f) for f in sorted(files)}


def table(path, rows):
    stream = io.StringIO()
    names = dict.fromkeys(k for row in rows for k in row)
    writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda handle: handle.write(stream.getvalue().encode("utf-8")))


def sensitivity(rows):
    groups = sorted({(r["probe"], r["reference"]) for r in rows})
    result = []
    for probe, reference in groups:
        subset = [r for r in rows if r["probe"] == probe and r["reference"] == reference]
        winners = Counter(r["winner"] for r in subset)
        result.append(dict(probe=probe, reference=reference, total=len(subset), outcomes=dict(winners)))
    return result


def confirmed(static, primary):
    sizes = PLAN["sizes"]
    if not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("Ring sizes must be nonempty and distinct")
    for rows in (static, primary):
        if [r["size"] for r in rows] != sizes:
            raise ValueError("Missing or repeated primary result")
    return all(r["winner"] == "chord" for r in static) and all(r["winner"] == "arc" for r in primary)


def summarize(controls, cases):
    static = [case["entropy"] for case in cases]
    rows = [r for case in cases for r in case["timing"]]
    primary = [r for r in rows if r["primary"]]
    return {
        "hypothesis_supported_on_all_sizes": confirmed(static, primary), "full_spin_absolute_errors": controls,
        "entropy": static, "time_primary": primary, "sensitivity_counts": sensitivity(rows),
        "diagnostics": [case["diagnostics"] for case in cases],
        "same_ground_state": dict(argument=argument(), rings=[case["frequency"] for case in cases]),
        "post_hoc": {
            "short_window": [dict(size=c["entropy"]["size"], **c["short_window"]) for c in cases],
            "exception_peaks": "Для вариантов с выигрышем хорды указаны первые локальные максимумы "
                               "выше 1% максимума в окне. Эти дополнительные проверки не меняют критерий.",
        },
        "limitations": limitations(),
    }


def limitations():
    return [
        "Ошибки строки S измерены в натах, t в единицах ℏ/J. Сравнение только внутри строки.",
        "from_entropy использует измеренную S и на дальних участках. Этот условный прогноз "
        "времени не участвует в выборе между дугой и хордой.",
        "Разные пороги и сетки относятся к одним и тем же кольцам. Доли побед не являются p-значениями.",
        "Время отсчитывается по максимуму во всём окне. Поздние пики могут изменить порог. "
        "Это не измерение предельной скорости и не детектор реального времени.",
        "Сравниваются два заданных профиля. Универсальность метрики и происхождение гравитации не проверены.",
    ]


def save(folder, controls, cases):
    paths = []
    for key in ("profiles", "timing", "exceptions"):
        path = folder / f"{key}.csv"
        table(path, [r for case in cases for r in case[key]])
        paths.append(path)
    report = summarize(controls, cases)
    example = max(cases, key=lambda case: case["entropy"]["size"])
    if "t_arc" in example["profiles"][0]:
        paths.append(folder / "prediction.png")
        save_figure(paths[-1], example)
    report["input_sha256"] = sources()
    report["output_sha256"] = {p.name: digest(p) for p in paths}
    report["runtime"] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    write_json(folder / "summary.json", report)
    return report
