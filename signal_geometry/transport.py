"""Transfer a single bond-calibrated slope from uniform to modulated XX rings."""

import numpy as np

from xxz_tomography.tomography import chord_length

from .acquisition import exchanges
from .detector import PLAN, PRIMARY, VARIANTS, positions
from .profiles import finite, settings_row

PROBES = PLAN["transport"]["probes"]
ALTERNATIVES = ("arc", "chord", "mirror")


def route_cost(couplings, receiver, channel):
    weights = 1 / couplings
    cumulative = np.cumsum(weights)
    coordinate = np.r_[0., cumulative[:-1]]
    if channel == "bond":
        coordinate += .5 * weights
    direct = coordinate[receiver] - coordinate[0]
    remainder = cumulative[-1] - direct
    return np.minimum(direct, remainder), np.abs(direct - remainder) / cumulative[-1]


def geometry(case, channel):
    size = case["size"]
    sites, near = positions(size)
    radius = np.concatenate((sites, -sites))
    train = np.tile(np.arange(len(sites)) < near, 2)
    couplings = exchanges(size, case["mode"], case["amplitude"])
    weighted, separation = route_cost(couplings, radius, channel)
    mirror, _ = route_cost(couplings[::-1], radius, channel)
    arc = np.abs(radius)
    lengths = dict(arc=arc, chord=chord_length(arc, size), weighted=weighted, mirror=mirror)
    return dict(radius=radius, train=train, separation=separation, lengths=lengths)


def calibrated(x, traces, channel):
    if not np.isfinite(traces["bond"]).all() or not np.isfinite(traces[channel]).all():
        return None
    centered = x - x.mean()
    if not centered @ centered > 0:
        raise ArithmeticError("The calibration distances are constant")
    slope = float((centered @ traces["bond"]) / (centered @ centered))
    intercept = np.mean(traces[channel] - slope * x)
    return float(intercept), slope


def calibrate(index, size, arrays):
    raw = {name: arrays[f"{index}_{name}"][:, 0] for name in PROBES}
    paths = geometry(dict(size=size, mode=0, amplitude=0), "bond")
    train = paths["train"]
    result = {}
    for variant in range(len(VARIANTS)):
        observing = {k: v[variant, train] for k, v in raw.items()}
        for name in ("arc", "chord"):
            x = paths["lengths"][name][train].astype(float)
            result[variant, name] = {k: calibrated(x, observing, k) for k in PROBES}
    return result


def estimate(lengths, calibration, variant, channel):
    curves, parameters = {}, {}
    for model, x in lengths.items():
        key = "chord" if model == "chord" else "arc"
        pair = calibration[variant, key][channel]
        if pair is None:
            continue
        intercept, slope = pair
        curves[model] = intercept + slope * x
        parameters.update({f"{key}_intercept": intercept, f"{key}_slope": slope})
    return curves, parameters


def metrics(values, curves, mask):
    observed = values[mask]
    absent = int(np.sum(~np.isfinite(observed)))
    row = dict(n=len(observed), missing=absent, complete=False, wins=False, precise=False)
    if absent or len(curves) != 4:
        return row
    if not np.all(observed > 0):
        raise ArithmeticError("Nonpositive arrival")
    errors = {k: float(np.sqrt(np.mean((v[mask] - observed) ** 2))) for k, v in curves.items()}
    relative = float(errors["weighted"] / observed.mean())
    row.update({f"rmse_{k}": value for k, value in errors.items()})
    return dict(row, complete=True, relative=relative, mean_time=float(observed.mean()),
                wins=errors["weighted"] < min(errors[k] for k in ALTERNATIVES),
                precise=relative <= PLAN["transport"]["relative_tolerance"])


def site_records(info, paths, series, curves):
    for i, radius in enumerate(paths["radius"]):
        predicted = {name: finite(pred[i]) for name, pred in curves.items()}
        yield dict(**info, r=int(radius), observed=finite(series[0, i]), peak=finite(series[2, i]),
                   calibration_radius=bool(paths["train"][i]), path_gap=float(paths["separation"][i]),
                   weighted_distance=float(paths["lengths"]["weighted"][i]), **predicted)


def channel_results(info, paths, signals, calibration):
    rows, detail = [], []
    for variant, series in enumerate(signals):
        curves, fitted = estimate(paths["lengths"], calibration, variant, info["channel"])
        score = metrics(series[0], curves, ~paths["train"])
        row = dict(**info, **settings_row(variant), **fitted, **score)
        rows.append(row)
        if variant == PRIMARY:
            detail.extend(site_records(info, paths, series, curves))
    return rows, detail


def transport(index, case, arrays, calibration):
    rows, detail = [], []
    for channel in PROBES:
        info = {k: case[k] for k in ("size", "mode", "amplitude")}
        info.update(channel=channel)
        result = channel_results(info, geometry(case, channel), arrays[f"{index}_{channel}"], calibration)
        rows.extend(result[0])
        detail.extend(result[1])
    return rows, detail
