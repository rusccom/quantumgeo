"""Evaluate the predeclared current-sign window on additional XX rings."""

import argparse
from pathlib import Path

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..diagnostics import sample
from ..run import sources
from .scoring import compare, sensitivity
from .selection import RULE, collect


def hashes():
    base = Path(__file__).resolve().parent
    files = [*base.glob("*.py"), base / "protocol.json"]
    current = {p.relative_to(base.parents[2]).as_posix(): digest(p) for p in sorted(files)}
    return {**sources(), **current}


def calculate():
    data = dict(sites=[], controls=[], scores=[])
    for variants, checks in collect():
        data["controls"].append(checks)
        for group in variants:
            data["scores"].append(compare(group))
            if group[0]["primary"]:
                data["sites"].extend(group)
    data["sensitivity"] = list(sensitivity(data["scores"]))
    return data


def run(folder):
    inputs = hashes()
    data = calculate()
    primary = {r["new"]: r for r in data["sensitivity"] if r["primary"]}
    if primary[True]["cases"] != 2 * len(RULE["new_sizes"]) or inputs != hashes():
        raise RuntimeError("Missing or inconsistent records")
    for key, rows in data.items():
        table(folder / f"{key}.csv", rows)
    outputs = {f"{k}.csv": digest(folder / f"{k}.csv") for k in data}
    summary = dict(**RULE, new=primary[True], prior=primary[False], example=sample(data["sites"]),
                   fields="base — прежняя доминанта, held — с устойчивым знаком. gained и lost считают "
                          "пары, которые соответственно стали или перестали совпадать по обоим направлениям.",
                   input_sha256=inputs, output_sha256=outputs)
    write_json(folder / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/current/persistence"))
    result = run(parser.parse_args().output)
    print(result["new"])


if __name__ == "__main__":
    main()
