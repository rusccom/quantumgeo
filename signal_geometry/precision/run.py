"""Evaluate the prespecified precision study and the two separate width comparisons."""

import argparse
import platform
from pathlib import Path

import numpy as np
import scipy

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..irregular.run import inputs as prior_inputs
from . import checks, figure, measure, report, sensitivity
from .channel import BASE, PLAN


def inputs():
    files = [*BASE.glob("*.py"), *BASE.glob("*.json"), measure.SOLUTIONS]
    own = {p.relative_to(BASE.parents[1]).as_posix(): digest(p) for p in sorted(files)}
    return {**prior_inputs(), **own}


def collect():
    tables, programs = measure.collect()
    chosen = sensitivity.evaluate(tables, programs)
    tables["programs"] = [report.packed(program) for program in programs]
    tables["selected"] = [entry | report.packed(program) for entry, program in chosen]
    return tables


def save(folder, tables):
    figure.save(folder / "precision.png", tables)
    for name, rows in tables.items():
        table(folder / f"{name}.csv", rows)
    paths = ["precision.png", *(f"{name}.csv" for name in tables)]
    return {path: digest(folder / path) for path in paths}


def run(folder):
    hashes = inputs()
    controls = checks.controls()
    tables = collect()
    outputs = save(folder, tables)
    if inputs() != hashes:
        raise RuntimeError("Experiment sources changed during calculation")
    result = dict(question=PLAN["question"], model=PLAN["base"], method=report.method(),
                  counts=report.describe(tables), scope=report.scope(), controls=controls,
                  theory=report.theory(), input_sha256=hashes, output_sha256=outputs,
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))
    write_json(folder / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/precision"))
    result = run(parser.parse_args().output)
    print(result["counts"]["all_widths"], result["controls"])


if __name__ == "__main__":
    main()
