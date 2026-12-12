"""Lock local peak times before computing paths, predictions or cover images."""

import json
from pathlib import Path

import numpy as np

from ..acquisition import exchanges
from ..detector import DETECTOR, PRIMARY, VARIANTS, peaks, positions
from ..profiles import finite, settings_row
from ..transport import estimate, geometry
from ..winding.experiment import BASE, DESIGN, arrival, baseline
from ..winding.folding import observe as cover
from .detector import detect
from .physics import observe

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def settings():
    prior = BASE["sizes"] + DESIGN["new_sizes"]
    sizes = PLAN["new_sizes"] + prior
    if len(set(sizes)) != len(sizes):
        raise ValueError("Repeated ring size")
    for size in sizes:
        for mode, amplitude in BASE["profiles"]:
            if mode == 1:
                yield dict(size=size, mode=mode, amplitude=amplitude, new=size not in prior)


def grid(case):
    size = case["size"]
    couplings = exchanges(size, case["mode"], case["amplitude"])
    step = DETECTOR["time_step"]
    time = np.arange(round(size * BASE["end_over_L"] / step) + 1) * step
    sites, count = positions(size)
    receivers = np.concatenate((sites[count:], -sites[count:]))
    return couplings, time, receivers


def measure(case):
    fields = observe(*grid(case))
    times = [detect(fields, variant) for variant in range(len(VARIANTS))]
    return times, fields["errors"]


def benchmark(case):
    couplings, time, radius = grid(case)
    ring, images, checks = cover(couplings, time, radius % case["size"])
    return ring, images, checks


def image_times(images, variant):
    epsilon, stride = VARIANTS[variant]
    step = stride * DETECTOR["time_step"]
    times = [peaks(image[::stride], step, epsilon)[0] for image in images.transpose(1, 0, 2)]
    return dict(image_right=times[0], image_left=times[2], image_middle=times[1],
                first=np.fmin.reduce(times, axis=0), summed=peaks(images[::stride].sum(axis=1), step, epsilon)[0])


def predictions(case, fit, variant):
    paths = geometry(case, "energy")
    far = ~paths["train"]
    curves, _ = estimate(paths["lengths"], fit, variant, "energy")
    return dict(r=paths["radius"][far], gap=paths["separation"][far], prediction=curves["weighted"][far])


def rows(case, fit, variant, local, images):
    columns = dict(**predictions(case, fit, variant), **local, **image_times(images, variant))
    for i, receiver in enumerate(columns["r"]):
        data = {k: finite(v[i]) for k, v in columns.items()}
        for name in ("left_confirm", "right_confirm"):
            data[name] = int(data[name])
        data.update(r=int(receiver), close=data["gap"] <= DESIGN["gap"])
        yield {**case, **settings_row(variant), **data}


def collect():
    records = [(case, *measure(case)) for case in settings()]
    fits = {size: baseline(size) for size in dict.fromkeys(c["size"] for c, _, _ in records)}
    for case, local, errors in records:
        ring, images, checks = benchmark(case)
        old = arrival(ring)
        if not np.allclose(old, local[PRIMARY]["ring"], atol=1e-9, rtol=0, equal_nan=True):
            raise ArithmeticError("Density-only times inconsistent with original ring")
        groups = [list(rows(case, fits[case["size"]], i, t, images)) for i, t in enumerate(local)]
        print("Compared", case, flush=True)
        yield groups, dict(**case, **errors, **checks)
