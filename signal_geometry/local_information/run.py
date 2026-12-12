"""Bound recovery of directional energies from simultaneous reduced spin states."""

import argparse
from pathlib import Path

from geometry_prediction.reporting import digest
from xxz_tomography.geometry.storage import write_json

from . import argument, verification


def sources():
    base = Path(__file__).resolve().parent
    root = base.parents[1]
    inputs = [*base.glob("*.py"), base.parent / "spin_control.py", root / "geometry_prediction/reporting.py"]
    original = root / "xxz_tomography/geometry"
    inputs.extend([original / "storage.py", original / "free_ring.py"])
    return {f.relative_to(root).as_posix(): digest(f) for f in sorted(inputs)}


def run(folder):
    result = dict(
        claim="Для L=4m≥8 существуют два чистых стационарных состояния XX с разными энергиями "
              "возбуждений по направлениям. На любых ≤L/2 спинах их редукции совпадают. "
              "На L/2+1 последовательных спинах они различимы без ошибки.",
        proof=argument.proof(), scope=argument.scope(), background=argument.background(),
        intervals=[verification.spin(size) for size in (8, 12, 16)],
        all_half_subsets=[verification.subsets(size) for size in (8, 12)],
        modes=[verification.compare(size) for size in (8, 12, 16, 24, 32, 64, 128, 256)],
        input_sha256=sources())
    write_json(folder / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/local_information"))
    print(run(parser.parse_args().output)["all_half_subsets"])


if __name__ == "__main__":
    main()
