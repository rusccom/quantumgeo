"""Evaluate the fixed two-pair readout and its all-size probability bound."""

import argparse
from pathlib import Path

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..run import sources
from . import argument, bound, figure, readout, spin_parity
from .readout import DESIGN


def inputs():
    base = Path(__file__).resolve().parent
    files = [*base.glob("*.py"), base / "protocol.json"]
    return {**sources(), **{f.relative_to(base.parents[2]).as_posix(): digest(f) for f in sorted(files)}}


def validate(size):
    observed = spin_parity.reference(size, *readout.rotations())
    model = readout.results(size)
    errors = []
    for key in ("bare", "mixed"):
        expected = 2 * model[key] - 1
        errors.extend([abs(observed[f"{key}_a"] - expected), abs(observed[f"{key}_b"] + expected)])
    if not all(e < 1e-9 for e in errors):
        raise ArithmeticError("Disagreement with the explicit spin readout")
    return dict(size=size, **observed, max_error=max(errors))


def summarize(rows, checks):
    return dict(question=DESIGN["question"], rule=DESIGN["readout"], time=readout.BLOCK_TIME,
                construction=argument.construction(), proof=argument.bound(), certificate=bound.certificate(),
                limits=readout.limit(), sizes=len(rows), passed=sum(r["meets_target"] for r in rows),
                worst=min(rows, key=lambda x: x["mixed"]), spin_controls=checks,
                noise=argument.noise(), scope=DESIGN["scope"],
                sources=["https://dlmf.nist.gov/10.2#E2", "https://dlmf.nist.gov/10.6#E3",
                         "https://dlmf.nist.gov/10.14#E4", "https://dlmf.nist.gov/10.12"])


def run(folder):
    hashes = inputs()
    checks = [validate(size) for size in (12, 16)]
    rows = [readout.results(size) for size in DESIGN["sizes"]]
    errors = [item for row in rows for item in readout.sensitivity(row)]
    report = summarize(rows, checks)
    table(folder / "accuracy.csv", rows)
    table(folder / "errors.csv", errors)
    figure.save(folder / "parity.png", rows, errors)
    if hashes != inputs():
        raise RuntimeError("Experiment sources changed during calculation")
    names = ("accuracy.csv", "errors.csv", "parity.png")
    report.update(input_sha256=hashes, output_sha256={k: digest(folder / k) for k in names})
    write_json(folder / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/active/parity"))
    result = run(parser.parse_args().output)
    print(result["certificate"])


if __name__ == "__main__":
    main()
