"""Cross-check a fixed detector against spin density matrices and the original ideal probabilities."""

import numpy as np

from ..active.response import propagation
from ..resources.plans import measurement
from . import spin
from .channel import response
from .settings import RULE


def examples():
    waves = propagation(12, 2.1)
    designs = [("site", 3, 1, 1), ("mode", 1, 5, 1), ("mode", 10, 6, 1), ("bare", 1, 5, 5),
               ("pair", 10, 5, 5), ("grouped", 1, 5, 2), ("grouped", 1, 5, 1), ("grouped", 10, 5, 3)]
    for family, start, width, bits in designs:
        base = "pair" if family == "grouped" else family
        config = measurement(waves, base, start, width)
        yield dict(size=12, time=2.1, family=family, start=start, width=width, p=.01, bits=bits, **config)


def explicit(plan, channel):
    errors = []
    for noise, shift in ((0., 0.), (.003, -.05), (.12, .17), (1., 0.)):
        time = plan["time"] + shift
        direct = spin.probabilities(plan, time, channel, noise)
        derived = (1 + response(plan, channel, noise)(time)) / 2
        errors.append(float(np.max(abs(direct - derived))))
    if not max(errors) < 1e-9:
        raise ArithmeticError(f"Mismatch in explicit spin calculation: {plan}, {channel}, {errors}")
    return dict(family=plan["family"], start=plan["start"], bits=plan["bits"],
                channel=channel, cases=len(errors), max_error=max(errors))


def check(receivers):
    differences = []
    for plan in receivers:
        expected = plan["ideal"] * (1 - 2 * plan["p"])**plan["bits"]
        actual = response(plan, "dephase", 0.)(plan["time"])
        differences.append(abs(actual - expected))
        if abs(plan["cost"] - plan["copies"] * (1 + plan["time"] + plan["depth"])) > 1e-9:
            raise ArithmeticError("Incorrect nominal time")
    if not max(differences) < RULE["allowance"]:
        raise ArithmeticError("Disagreement with the frozen receiver")
    return dict(ideal_max_error=max(differences),
                spin=[explicit(plan, name) for plan in examples() for name in RULE["channels"]])
