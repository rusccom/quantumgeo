"""Run the registered comparison with a common clock, detector and time window."""

import json
from pathlib import Path

import numpy as np

from ..acquisition import exchanges, measure
from ..detector import DETECTOR, PLAN, PRIMARY, peaks
from ..profiles import finite
from ..transport import calibrate, estimate, geometry
from .folding import observe

DESIGN = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
BASE = PLAN["transport"]


def arrival(signal):
    return peaks(signal, DETECTOR["time_step"], DETECTOR["epsilon"])[0]


def detect(ring, images):
    separate = np.array([arrival(image) for image in images.transpose(1, 0, 2)])
    first = np.fmin.reduce(separate, axis=0)
    return dict(ring=arrival(ring), sum=arrival(images.sum(axis=1)), first=first)


def experiment(size, amplitude, calibration):
    case = dict(size=size, mode=1, amplitude=amplitude)
    paths = geometry(case, "energy")
    far = ~paths["train"]
    radius = paths["radius"][far]
    curves, _ = estimate(paths["lengths"], calibration, PRIMARY, "energy")
    step = DETECTOR["time_step"]
    time = np.arange(round(size * BASE["end_over_L"] / step) + 1) * step
    ring, images, checks = observe(exchanges(**case), time, radius % size)
    times = detect(ring, images)
    rows = []
    for i, r in enumerate(radius):
        clocks = {k: finite(v[i]) for k, v in times.items()}
        gap = float(paths["separation"][far][i])
        rows.append(dict(r=int(r), gap=gap, close=gap <= DESIGN["gap"],
                         prediction=float(curves["weighted"][far][i]), **clocks))
    return rows, checks


def baseline(size):
    _, data = measure(dict(family="transport", size=size, mode=0, amplitude=0.))
    return calibrate(0, size, {f"0_{k}": v for k, v in data.items()})


def crosscheck(rows, reference, size, amplitude):
    differences = []
    for row in rows:
        prior = reference[size, amplitude, row["r"]]
        for old, new in (("observed", "ring"), ("weighted", "prediction")):
            if (prior[old] is None) != (row[new] is None):
                raise ArithmeticError("Peak availability changed on original ring")
            if prior[old] is not None:
                differences.append(abs(prior[old] - row[new]))
    if max(differences) > 1e-9:
        raise ArithmeticError("Could not reproduce original first peaks or forecasts")
    return max(differences)


def collect(reference):
    sizes = DESIGN["new_sizes"]
    if set(sizes).intersection(BASE["sizes"]):
        raise ValueError("Original and new rings must be distinct")
    for size in sizes + BASE["sizes"]:
        calibration = baseline(size)
        for mode, amplitude in BASE["profiles"]:
            if mode != 1:
                continue
            info = dict(size=size, amplitude=amplitude, new=size in sizes)
            rows, checks = experiment(size, amplitude, calibration)
            if not info["new"]:
                checks["primary_difference"] = crosscheck(rows, reference, size, amplitude)
            print("Compared", info, flush=True)
            yield info, rows, checks
