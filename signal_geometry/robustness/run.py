"""Evaluate the frozen receivers and report the follow-up adjustment separately."""

import argparse
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import scipy

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..resources.run import inputs as prior_inputs
from . import adjustment, analysis, argument, bound, controls, duration, figure, scaling_figure
from .settings import BASE, RULE, TABLES, receivers


def inputs():
    files = [*BASE.glob("*.py"), *BASE.glob("*.json"), *(TABLES / f for f in RULE["tables"])]
    own = {p.relative_to(BASE.parents[1]).as_posix(): digest(p) for p in sorted(files)}
    return {**prior_inputs(), **own}


def collect():
    plans = list(receivers())
    checks = controls.check(plans)
    cases, grid_error = analysis.collect(plans)
    checks.update(grid_excess=grid_error, grid_points_per_interval=65, frozen_plans=len(plans))
    data = dict(cases=cases, comparisons=list(analysis.pairs(cases)),
                adjusted=adjustment.retime(plans), scaling=list(adjustment.scaling()))
    return data, checks


def changes(rows):
    for source in ("joint", "grouped", "perfect"):
        selected = [r for r in rows if r["source"] == source]
        yield dict(source=source, cases=len(selected),
                   before=dict(Counter(r["old_status"] for r in selected)),
                   after=dict(Counter(r["status_at_old_n"] for r in selected)),
                   lowest_after_at_old_n=min(r["success_at_old_n"] for r in selected),
                   at_search_edge=sum(abs(r["shift"]) >= .25 - 1e-10 for r in selected))


def summary(data, checks):
    rows = data["cases"]
    return dict(question=RULE["question"], model=RULE["noise"], channels=RULE["channels"],
                frozen=RULE["frozen"], primary=RULE["primary"], scope=RULE["scope"], timing=RULE["timing"],
                contrasts=argument.channels(), strings=argument.strings(), interval_method=argument.timing(),
                contraction=bound.contraction(), propagation=bound.propagation(), copy_bound=bound.cost(),
                inverse_width=bound.scaling(), controls=checks, cases=len(rows),
                time_window=duration.dispersion() + duration.coefficients() + duration.budget(),
                worst_gap=max(r["upper"] - r["lower"] for r in rows),
                uncertain_counts=sum(r["n_low"] != r["n_high"] for r in rows),
                unchanged=list(analysis.overview(rows, data["comparisons"])),
                follow_up=adjustment.EXTRA, adjustments=list(changes(data["adjusted"])),
                versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                references=RULE["background"] + ["https://dlmf.nist.gov/10.19#E8"])


def run(folder):
    hashes = inputs()
    data, checks = collect()
    report = summary(data, checks)
    for name, rows in data.items():
        table(folder / f"{name}.csv", rows)
    figure.save(folder / "adjustment.png", data["adjusted"])
    scaling_figure.save(folder / "scaling.png", data)
    if inputs() != hashes:
        raise RuntimeError("Experiment sources changed during calculation")
    names = [f"{key}.csv" for key in data] + ["adjustment.png", "scaling.png"]
    report.update(input_sha256=hashes, output_sha256={k: digest(folder / k) for k in names})
    write_json(folder / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/robustness"))
    result = run(parser.parse_args().output)
    print(result["cases"], result["worst_gap"], result["uncertain_counts"])


if __name__ == "__main__":
    main()
