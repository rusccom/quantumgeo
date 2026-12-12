"""Compute XX observables without a velocity estimate or an antipodal reference."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from xxz_tomography.geometry.arrival import arrivals, bond_response, unfold
from xxz_tomography.geometry.free_ring import free_ring
from xxz_tomography.geometry.validation import full_reference

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def endpoint(size, width, step):
    count = round(size * width / step)
    if abs(count * step - size * width) > 1e-10:
        raise ValueError("Window endpoint must be sampled exactly")
    return count + 1


def observe(size):
    step = PLAN["time_step"] / PLAN["step_divisor"]
    times = step * np.arange(endpoint(size, max(PLAN["windows"]), step))
    raw = free_ring(size, times)
    point = raw["point_chi"]
    total = point[:, 0] + point[:, -1] + 2 * point[:, 1:-1].sum(axis=1)
    defect = float(np.max(np.abs(total)))
    if not np.isfinite(defect) or defect > 1e-9:
        raise ArithmeticError("Total spin response is not conserved")
    return dict(raw, bond=bond_response(point), spin_error=defect)


def reference_errors(size):
    times = np.arange(endpoint(size, 0.85, 0.025)) * 0.025
    raw = free_ring(size, times)
    energy, entropy, response = full_reference(size, 0., times)
    errors = dict(energy=abs(energy - raw["energy"]),
                  entropy=np.max(abs(entropy - raw["entropy"])),
                  response=np.max(abs(response - unfold(raw["point_chi"]))))
    if not np.all(np.isfinite(list(errors.values()))) or max(errors.values()) > 1e-9:
        raise ArithmeticError(f"Full-space verification failed for L={size}")
    return {"size": size, **errors}


def variants():
    levels = [(key, f) for key, fractions in PLAN["fractions"].items() for f in fractions]
    for probe, window, level, stride in product(PLAN["probes"], PLAN["windows"], levels,
                                                (PLAN["step_divisor"], 1)):
        settings = dict(probe=probe, reference=level[0], fraction=level[1], window=window)
        primary = settings == PLAN["primary"] and stride == PLAN["step_divisor"]
        yield dict(settings, stride=stride, primary=primary)


def trace_window(size, sample, variant):
    trace = sample["bond"] if variant["probe"] == "bond" else sample["point_chi"]
    time = sample["time"][::variant["stride"]]
    end = endpoint(size, variant["window"], time[1])
    indices = slice(0, end * variant["stride"], variant["stride"])
    return time[:end], trace[indices]


def measure(size, sample, variant):
    time, trace = trace_window(size, sample, variant)
    return arrivals(time, trace, variant["fraction"], variant["reference"])[0]
