"""Bound the total time needed to distinguish the stationary XX pair with imperfect readout."""

import argparse
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import scipy

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..active.parity.run import inputs as active_inputs
from . import argument, figure, modes, plans, search, validation
from .design import BASE, ERROR, PLAN, scenarios
from .grouped import figure as comparison
from .grouped import report as grouped


def inputs():
    base = Path(__file__).resolve().parent
    files = [*base.rglob("*.py"), *base.rglob("protocol.json")]
    own = {f.relative_to(base.parents[1]).as_posix(): digest(f) for f in sorted(files)}
    return {**active_inputs(), **own}


def collect():
    results = dict(plans=[], grid=[], fixed=[], perfect=[])
    for size in PLAN["sizes"]:
        rows, stats = search.solve(size, scenarios())
        results["grid"].append(stats)
        results["plans"].extend(plans.realize(size, r) for r in rows)
        results["fixed"].extend(validation.previous(size))
        results["perfect"].append(modes.perfect(size))
    return results


def overview(rows):
    for name, scenario in scenarios():
        selected = [r for r in rows if r["scenario"] == name and r["group"] == "all"]
        yield dict(scenario=name, **scenario, winners=dict(Counter(r["family"] for r in selected)),
                   largest=selected[-1], worst_gap=max(r["relative_gap"] for r in selected),
                   later_improvement_excluded=all(r["beyond_window_excluded"] for r in selected),
                   larger_batch_excluded=all(r["copy_cap_excluded"] for r in selected))


def summarize(results, checks):
    rows = results["plans"]
    return dict(question=PLAN["question"], model=PLAN["base"], primary=BASE, target=PLAN["target"],
                costs=PLAN["objective"], noise=PLAN["errors"], scope=PLAN["scope"], sizes=PLAN["sizes"],
                optimal_angle=argument.angle(), perfect_block=argument.perfect(), search=argument.search(),
                limits=argument.limits(), controls=checks, schemes=PLAN["families"], rows=len(rows),
                scenarios=list(overview(rows)), worst_gap=max(r["relative_gap"] for r in rows),
                target_gap=PLAN["gap"], contrast_allowance=ERROR, references=PLAN["background"],
                versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))


def run(folder):
    hashes = inputs()
    checks = validation.controls()
    results = collect()
    report = summarize(results, checks)
    report["grouped"] = grouped.collect(results)
    for name, rows in results.items():
        table(folder / f"{name}.csv", rows)
    figure.save(folder / "resources.png", results["plans"])
    comparison.save(folder / "grouped.png", results["grouped"])
    if inputs() != hashes:
        raise RuntimeError("Experiment sources changed during calculation")
    names = [f"{key}.csv" for key in results] + ["resources.png", "grouped.png"]
    report.update(input_sha256=hashes, output_sha256={k: digest(folder / k) for k in names})
    write_json(folder / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/resources"))
    result = run(parser.parse_args().output)
    print(result["rows"], result["worst_gap"], result["scenarios"][0]["winners"])


if __name__ == "__main__":
    main()
