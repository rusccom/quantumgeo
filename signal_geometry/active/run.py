"""Run the active readout on the stationary pair from local_information."""

import argparse
import platform
from pathlib import Path

import numpy as np
import scipy

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from . import argument, controls, figure, front
from .front import PLAN


def sources():
    base = Path(__file__).resolve().parent
    root = base.parents[1]
    files = [*base.glob("*.py"), base / "protocol.json", base.parent / "spin_control.py",
             base.parent / "local_information/verification.py", base.parent / "detector.py",
             root / "geometry_prediction/reporting.py"]
    files.extend(root / f"xxz_tomography/geometry/{name}.py" for name in ("free_ring", "storage"))
    return {f.relative_to(root).as_posix(): digest(f) for f in sorted(files)}


def slopes(rows):
    tail = [r for r in rows if r["size"] >= 512]
    x = np.log([r["size"] for r in tail])
    result = {}
    for key in ("peak_time", "shift", "height", "copies"):
        y = np.log([r[key] for r in tail])
        result[key] = float(np.polyfit(x, y, 1)[0])
    return result


def accuracy(rows):
    tail = [r for r in rows if r["size"] >= 256]
    result = {}
    for key, limit in (("time_error", .05), ("height_error", .05), ("copies_error", .10)):
        worst = max(tail, key=lambda r: r[key])
        count = sum(r[key] <= limit for r in tail)
        result[key] = dict(limit=limit, within=count, total=len(tail), worst=worst[key], size=worst["size"])
    return result


def summarize(data, checks):
    rows = data["sites"]
    return dict(question=PLAN["question"], rule=PLAN["primary"], target=PLAN["target"], sizes=len(rows),
                first_airy_derivative_zero=front.AIRY_ROOT, first_bessel_zero=front.BLOCK_TIME,
                relative_errors_from_256=accuracy(rows), log_slopes_from_512=slopes(rows),
                measurements=PLAN["measurement"], missing="Пустая ячейка означает, что цель не достигнута в окне.",
                receivers="В intervals.csv приведены расстояния D, успех равен (1+D)/2. "
                          "quarter — угол π/2, half — угол π. front — время t_A, fixed — первый нуль J₀.",
                max_spin_difference=max(max(r[k] for k in ("occupations", "pair", "broad")) for r in checks),
                spin_controls=checks, response=argument.response(), scaling=argument.scaling(),
                blocks=argument.blocks(), scope=PLAN["scope"], sources=PLAN["sources"],
                runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))


def run(folder):
    inputs = sources()
    checks = [controls.full_space(size, a) for size in (8, 12) for a in (0., np.pi / 2, -np.pi / 2, np.pi)]
    rows = [front.measure(size) for size in PLAN["sizes"]]
    data = dict(sites=rows, intervals=[front.intervals(r) for r in rows], checks=[controls.spectral(r) for r in rows])
    summary = summarize(data, checks)
    for k, entries in data.items():
        table(folder / f"{k}.csv", entries)
    figure.save(folder / "readout.png", rows)
    files = [*(f"{k}.csv" for k in data), "readout.png"]
    if inputs != sources():
        raise RuntimeError("Experiment sources changed during calculation")
    summary.update(input_sha256=inputs, output_sha256={k: digest(folder / k) for k in files})
    write_json(folder / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/active"))
    result = run(parser.parse_args().output)
    print(result["relative_errors_from_256"])


if __name__ == "__main__":
    main()
