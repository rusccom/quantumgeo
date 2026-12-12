"""Evaluate the local energy-current detector and its directional limitations."""

import argparse
import platform
from pathlib import Path

import matplotlib
import numpy as np
import scipy

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..acquisition import inputs
from ..run import source_hashes
from . import ambiguity, controls, diagnostics, figure, metrics, physics
from .experiment import PLAN, collect


def sources():
    base = Path(__file__).resolve().parent
    dependencies = source_hashes({"input_sha256": inputs()})
    for folder in (base, base.parent / "winding"):
        files = [*folder.glob("*.py"), folder / "protocol.json"]
        for path in sorted(files):
            dependencies[path.relative_to(base.parents[1]).as_posix()] = digest(path)
    return dependencies


def calculate():
    data = dict(sites=[], scores=[], controls=[])
    for variants, checks in collect():
        data["controls"].append(checks)
        for group in variants:
            data["scores"].extend(metrics.evaluate(group))
            if group[0]["primary"]:
                data["sites"].extend(group)
    data["sensitivity"] = list(metrics.sensitivity(data["scores"]))
    return data


def summarize(data, checks):
    primary = {r["new"]: r for r in data["sensitivity"] if r["primary"]}
    if primary[True]["cases"] != 2 * len(PLAN["new_sizes"]):
        raise ValueError("Missing new comparison")
    return dict(question=PLAN["question"], timing=PLAN["timing"], direction=PLAN["direction"],
                new=primary[True], prior=primary[False], scope=PLAN["scope"], equations=physics.equations(),
                fields={"ring": "Плотность", "flux": "Ток I/v", "local": "Локальное разделение с доминированием",
                        "raw": "Без условия доминирования", "summed": "Сумма трёх образов", "first": "Пик первого образа",
                        "unpaired": "Есть локальное время, нет пика этого образа в окне",
                        "missed": "Есть пик образа, нет локального времени", "confirm": "Индекс подтверждения с нуля"},
                spin_reference=checks, max_continuity=max(r["continuity"] for r in data["controls"]),
                runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                             matplotlib=matplotlib.__version__))


def run(folder):
    hashes = sources()
    checks = [controls.compare(size) for size in (10, 12)]
    data = calculate()
    result = summarize(data, checks)
    rows = [r for r in data["sites"] if r["new"]]
    details = diagnostics.describe(rows)
    for k, entries in data.items():
        table(folder / f"{k}.csv", entries)
    write_json(folder / "ambiguity.json", ambiguity.report())
    write_json(folder / "diagnostics.json", details)
    figure.save(folder / "current.png", rows, details)
    names = [*(f"{k}.csv" for k in data), "current.png", "ambiguity.json", "diagnostics.json"]
    if hashes != sources():
        raise RuntimeError("Experiment sources changed during calculation")
    result.update(input_sha256=hashes, output_sha256={k: digest(folder / k) for k in names})
    write_json(folder / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/current"))
    result = run(parser.parse_args().output)
    print(result["new"])


if __name__ == "__main__":
    main()
