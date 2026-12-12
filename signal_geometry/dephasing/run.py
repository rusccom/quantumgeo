"""Evaluate the fixed dephasing schedules and record the scope of the analytical bounds."""

import argparse
import platform
from pathlib import Path

import numpy as np

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..robustness.run import inputs as prior_inputs
from . import argument, checks, circuits, entropy, figure, limits, propagate, traffic
from .circuits import BASE, PLAN


def inputs():
    files = [*BASE.glob("*.py"), BASE / "protocol.json"]
    own = {p.relative_to(BASE.parents[1]).as_posix(): digest(p) for p in sorted(files)}
    return {**prior_inputs(), **own}


def series(width, name):
    layers = circuits.program(name, width)
    costs = limits.schedule(width, layers)
    for error in PLAN["noise"]:
        effect = propagate.evolve(width, width // 2, layers, error)
        stats = propagate.inspect(effect)
        bounds = limits.certificates(costs, error)
        limits.validate(stats, bounds)
        analytic = checks.formula(name, effect, error)
        if analytic is not None and analytic > 1e-8:
            raise ArithmeticError("Disagreement with the explicit formula")
        yield dict(width=width, schedule=name, error=error, **costs, **stats,
                   **bounds, **entropy.bound(effect, layers, error), formula_error=analytic)


def summarize(rows, controls):
    return dict(question=PLAN["question"], model=PLAN["base"], scope=PLAN["limits"],
                observables=argument.reduction(), general=entropy.argument() + entropy.conclusion(),
                convexity=entropy.convexity(),
                coverage=argument.coverage(), visits=traffic.transfer() + traffic.flux(),
                strong=argument.angles() + argument.projection(), split=checks.split_argument(),
                threshold=1 - float(np.sqrt(np.sqrt(2) - 1)), cases=len(rows), controls=controls,
                widest=[r for r in rows if r["width"] == max(PLAN["widths"]) and r["error"] in (.01, .1)],
                trace_error=max(abs(r["trace"] - 1) for r in rows), min_eigenvalue=min(r["smallest"] for r in rows),
                formula_error=max(r["formula_error"] for r in rows if r["formula_error"] is not None),
                open_question="Ограничена ли величина B при слабой дефазировке без ограничений на расписание?",
                reference="https://doi.org/10.1016/0001-8708(73)90011-X",
                versions=dict(python=platform.python_version(), numpy=np.__version__))


def run(folder):
    hashes = inputs()
    controls = checks.small()
    rows = [r for width in PLAN["widths"] for name in PLAN["schedules"] for r in series(width, name)]
    report = summarize(rows, controls)
    table(folder / "schedules.csv", rows)
    figure.save(folder / "coherence.png", rows)
    if inputs() != hashes:
        raise RuntimeError("Experiment sources changed during calculation")
    names = ("schedules.csv", "coherence.png")
    report.update(input_sha256=hashes, output_sha256={k: digest(folder / k) for k in names})
    write_json(folder / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/dephasing"))
    result = run(parser.parse_args().output)
    print(result["cases"], result["trace_error"], result["formula_error"])


if __name__ == "__main__":
    main()
