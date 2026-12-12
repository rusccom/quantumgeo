"""Exploratory retiming of existing circuits and a finite-size check of the noise limit."""

import json
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from ..active.decision import success
from .channel import response
from .settings import BASE, RULE, TARGET, perfect
from .timing import bracket, performance

EXTRA = json.loads((BASE / "adjustment.json").read_text(encoding="utf-8"))
FOCUS = RULE["focus"]


def objective(plan, signals, time):
    bounds = [bracket(f, time, FOCUS["radius"]) for f in signals]
    limits = {k: min(b[k] for b in bounds) for k in ("lower", "upper")}
    result = performance({**plan, "time": time}, limits)
    if result["n_low"] != result["n_high"] or result["result"] == "uncertain":
        raise ArithmeticError("Unresolved adjustment")
    return dict(center=time, n=result["n_high"], cost=result["cost_high"],
                success_at_old_n=result["success_low"], status_at_old_n=result["result"],
                success_at_n=float(success(limits["lower"], result["n_high"])))


def adjust(plan):
    signals = [lru_cache(maxsize=None)(response(plan, c, FOCUS["error"])) for c in RULE["channels"]]
    steps = EXTRA["steps_each_side"]
    times = (plan["time"] + k * EXTRA["step"] for k in range(-steps, steps + 1))
    candidates = [objective(plan, signals, t) for t in times]
    current = candidates[steps]
    best = min(candidates, key=lambda x: (x["n"], x["center"]))
    return dict(size=plan["size"], p=plan["p"], source=plan["source"], family=plan["family"],
                groups_or_bits=plan["bits"], old_time=plan["time"], old_n=plan["copies"],
                old_success=current["success_at_old_n"], old_status=current["status_at_old_n"],
                needed_before=current["n"], cost_before_at_target=current["cost"],
                shift=best["center"] - current["center"], **best)


def retime(receivers):
    return [adjust(r) for r in receivers if r["eta"] in (None, FOCUS["eta"])]


def crossing(plan, channel):
    width, time = plan["width"], plan["time"]
    factor = 1 - 2 * EXTRA["readout"]
    threshold = (2 * TARGET - 1) / factor

    def signal(gamma):
        return response(plan, channel, gamma / width)(time)

    gamma95 = brentq(lambda g: signal(g) - threshold, 0., max(EXTRA["gamma"]))
    if abs(signal(gamma95) - threshold) > 1e-10:
        raise ArithmeticError("Unverified crossing")
    return signal, dict(gamma95=gamma95, error95=gamma95 / width, gamma95_limit=float(-np.log(threshold)))


def scaling():
    for size in EXTRA["sizes"]:
        plan = perfect(size, 0.)
        for name in RULE["channels"]:
            signal, limit = crossing(plan, name)
            for gamma in EXTRA["gamma"]:
                yield dict(size=size, width=plan["width"], channel=name, gamma=gamma,
                           contrast=signal(gamma), limit=float(np.exp(-gamma)), **limit)
