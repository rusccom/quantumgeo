"""Prespecified comparisons across detector settings, sizes and observables."""

from collections import Counter

import numpy as np

from .acquisition import settings
from .detector import PLAN, PRIMARY, VARIANTS
from .profiles import homogeneous, settings_row
from .transport import PROBES, calibrate, transport


def verify(record):
    cases = [{k: v for k, v in case.items() if k != "diagnostics"} for case in record["cases"]]
    if cases != list(settings()) or list(map(tuple, record["variants"])) != list(VARIANTS):
        raise ValueError("Unexpected order of experiments or detector settings")
    return cases


def calibrations(cases, arrays):
    controls = [(c["size"], i) for i, c in enumerate(cases)
                if c["family"] == "transport" and (c["mode"], c["amplitude"]) == (0, 0.)]
    if [size for size, _ in controls] != PLAN["transport"]["sizes"]:
        raise ValueError("Expected one uniform calibration per ring size")
    return {size: calibrate(i, size, arrays) for size, i in controls}


def compare(record, arrays):
    cases = verify(record)
    fits = calibrations(cases, arrays)
    output = dict(homogeneous=[], homogeneous_sites=[], transport=[], transport_sites=[])
    for index, case in enumerate(cases):
        family = case["family"]
        if family == "homogeneous":
            rows, sites = homogeneous(index, case, arrays)
        else:
            rows, sites = transport(index, case, arrays, fits[case["size"]])
        output[family].extend(rows)
        output[f"{family}_sites"].extend(sites)
    return output


def counts(rows):
    if not rows:
        raise ValueError("Empty transport comparison")
    matched = sum(r["wins"] and r["precise"] for r in rows)
    return dict(total=len(rows), complete=sum(r["complete"] for r in rows),
                wins=sum(r["wins"] for r in rows), within_tolerance=sum(r["precise"] for r in rows),
                both=matched, all_pass=matched == len(rows))


def channel_summary(rows):
    out = counts(rows)
    complete = [r for r in rows if r["complete"]]
    if complete:
        relative = [r["relative"] for r in complete]
        out.update(median_relative=float(np.median(relative)), max_relative=max(relative))
    return out


def transfer(rows, mode):
    selected = [r for r in rows if r["mode"] == mode and r["primary"]]
    channels = {k: channel_summary([r for r in selected if r["channel"] == k]) for k in PROBES}
    return dict(**counts(selected), channels=channels)


def outcome(rows):
    channels = ("entropy", "point", "bond")
    winners = {k: dict(Counter(r["winner"] for r in rows if r["channel"] == k)) for k in channels}
    targets = {"entropy": "chord", "point": "arc", "bond": "arc"}
    failures = [r for r in rows if r["winner"] != targets[r["channel"]]]
    fields = ("size", "delta", "channel", "winner", "arc_slope", "arc_rmse", "chord_rmse")
    exceptions = [{k: r.get(k) for k in fields} for r in failures]
    return dict(outcomes=winners, all_pass=not failures, exceptions=exceptions)


def profile_summary(rows):
    primary = [r for r in rows if r["primary"]]
    return dict(interacting=outcome([r for r in primary if r["delta"]]),
                uniform_xx=outcome([r for r in primary if not r["delta"]]))


def sensitivity(results):
    for i, (epsilon, stride) in enumerate(VARIANTS):
        pairs = [r for r in results["homogeneous"] if r["delta"] and r.get("epsilon") == epsilon
                 and r["stride"] == stride]
        cases = [r for r in results["transport"] if r["mode"] == 1
                 and (r["epsilon"], r["stride"]) == (epsilon, stride)]
        row = dict(**settings_row(i), **counts(cases))
        row.update({f"{k}_both": counts([r for r in cases if r["channel"] == k])["both"] for k in PROBES})
        for name in ("point", "bond"):
            scores = [r for r in pairs if r["channel"] == name]
            row[f"interacting_{name}_arc"] = sum(r["winner"] == "arc" for r in scores)
            row[f"interacting_{name}_total"] = len(scores)
        yield row


def checks(record):
    data = [c["diagnostics"] for c in record["cases"]]
    names = ("spin_error", "total_spin_error", "prefix_error", "energy_error", "krylov_error")
    maximum = {k: max(d[k] for d in data if k in d) for k in names}
    xx = [max(c["max_absolute_errors"].values()) for c in record["checks"]["inhomogeneous"]]
    xxz = [max(c[f"{k}_error"] for k in ("point", "bond", "energy", "entropy"))
           for c in record["checks"]["interacting"]]
    return dict(max_errors=maximum, max_full_space_difference=max(xx + xxz), primary_index=PRIMARY)
