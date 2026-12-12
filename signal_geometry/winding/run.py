"""Analyze winding contributions to energy peaks using the original measurements."""

import argparse
from pathlib import Path

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..acquisition import read
from ..analysis import compare
from ..run import source_hashes
from .experiment import DESIGN, collect
from .folding import argument
from .metrics import evaluate, summary


def reference(folder):
    record, arrays = read(folder)
    sites = compare(record, arrays)["transport_sites"]
    rows = {(r["size"], r["amplitude"], r["r"]): r for r in sites
            if r["mode"] == 1 and r["channel"] == "energy" and not r["calibration_radius"]}
    base = Path(__file__).resolve().parent
    files = [*base.glob("*.py"), base / "protocol.json"]
    sources = {p.relative_to(base.parents[1]).as_posix(): digest(p) for p in sorted(files)}
    inputs = {p: digest(folder / p) for p in ("acquisition.json", "peaks.npz")}
    return rows, dict(sources={**source_hashes(record), **sources}, measurements=inputs)


def run(folder):
    original, hashes = reference(folder)
    target = folder / "winding"
    data = dict(sites=[], scores=[], controls=[])
    for info, rows, checks in collect(original):
        data["sites"].extend({**info, **row} for row in rows)
        data["scores"].extend({**info, **row} for row in evaluate(rows))
        data["controls"].append({**info, **checks})
    for key, rows in data.items():
        table(target / f"{key}.csv", rows)
    results = dict(question=DESIGN["question"], criterion=DESIGN["criterion"],
                   new=summary(data["scores"], True), original=summary(data["scores"], False),
                   argument=argument(), scope=DESIGN["scope"], input_sha256=hashes,
                   output_sha256={f"{k}.csv": digest(target / f"{k}.csv") for k in data})
    write_json(target / "summary.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results"))
    args = parser.parse_args()
    result = run(args.output)
    print(result["new"])


if __name__ == "__main__":
    main()
