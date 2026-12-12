"""Accept a local candidate only after one bond transit of uninterrupted flow."""

import json
from pathlib import Path

import numpy as np

from ...detector import DETECTOR, PRIMARY, VARIANTS
from ...winding.experiment import BASE, DESIGN, baseline
from ..detector import detect, direction
from ..experiment import PLAN, benchmark, grid, rows
from ..physics import observe

RULE = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def settings():
    prior = PLAN["new_sizes"]
    sizes = RULE["new_sizes"] + prior + DESIGN["new_sizes"] + BASE["sizes"]
    if len(set(sizes)) != len(sizes):
        raise ValueError("Repeated sizes in the follow-up")
    for size in RULE["new_sizes"] + prior:
        for mode, amplitude in BASE["profiles"]:
            if mode == 1:
                yield dict(size=size, mode=mode, amplitude=amplitude, new=size not in prior)


def sustained(flux, steps):
    index = np.arange(len(flux))[:, None]
    last_bad = np.maximum.accumulate(np.where(flux > 0, -1, index), axis=0)
    return index - last_bad > steps


def filtered(fields, variant):
    epsilon, stride = VARIANTS[variant]
    dt = DETECTOR["time_step"] * stride
    density = fields["energy"][::stride]
    scaled = fields["current"][::stride] / fields["speed"]
    steps = np.ceil(RULE["window"] / (dt * fields["speed"])).astype(int)
    signals = {}
    for key, sign in (("right", 1), ("left", -1)):
        channel = (density + sign * scaled) / 2
        allowed = sustained(sign * scaled, steps) & (abs(channel) > abs((density - sign * scaled) / 2))
        t, confirmed = direction(channel, allowed, dt, epsilon, variant == PRIMARY)
        signals[f"held_{key}"] = t
        signals[f"held_{key}_confirm"] = confirmed.astype(int)
    return dict(**signals, held=np.fmin(signals["held_right"], signals["held_left"]))


def measure(case):
    fields = observe(*grid(case))
    times = [dict(**detect(fields, i), **filtered(fields, i)) for i in range(len(VARIANTS))]
    return times, fields["errors"]


def collect():
    records = [(case, *measure(case)) for case in settings()]
    fits = {size: baseline(size) for size in dict.fromkeys(c["size"] for c, _, _ in records)}
    for case, local, errors in records:
        _, images, checks = benchmark(case)
        groups = [list(rows(case, fits[case["size"]], i, t, images)) for i, t in enumerate(local)]
        print("Compared", case, flush=True)
        yield groups, dict(**case, **errors, **checks)
