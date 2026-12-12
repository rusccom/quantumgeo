"""Fit two parameters on the near interval and extrapolate to disjoint receivers."""

import numpy as np

from .measurements import PLAN, measure, variants


def interval(size, key):
    start, stop = PLAN["ranges_in_sixteenths"][key]
    return np.arange((size * start + 15) // 16, size * stop // 16 + 1)


def model_columns(size, sites, entropy):
    arc = sites.astype(float)
    chord = size / np.pi * np.sin(np.pi * arc / size)
    static = {"arc": np.log(arc), "chord": np.log(chord)}
    timing = {"arc": arc, "chord": chord, "from_entropy": np.exp(3 * entropy[sites])}
    return static, timing


def extrapolate(x, y, count):
    design = np.column_stack([np.ones_like(x), x])
    coef, _, rank, _ = np.linalg.lstsq(design[:count], y[:count], rcond=None)
    if rank != 2 or not np.all(np.isfinite(coef)):
        raise ArithmeticError("Calibration is not identifiable")
    forecast = design @ coef
    error = float(np.sqrt(np.mean((forecast[count:] - y[count:]) ** 2)))
    return forecast, dict(intercept=float(coef[0]), slope=float(coef[1]), rmse=error)


def evaluate(columns, observed, count):
    lost_train = int(np.sum(~np.isfinite(observed[:count])))
    lost_far = int(np.sum(~np.isfinite(observed[count:])))
    scores = dict(missing_near=lost_train, missing_far=lost_far, winner="incomplete")
    forecast = {}
    if lost_train + lost_far:
        return scores, forecast
    for name, x in columns.items():
        forecast[name], metrics = extrapolate(x, observed, count)
        scores.update({f"{name}_{key}": val for key, val in metrics.items()})
    arc, chord = scores["arc_rmse"], scores["chord_rmse"]
    scores["winner"] = "tie" if arc == chord else ("arc" if arc < chord else "chord")
    return scores, forecast


def profile_rows(size, sites, count, series):
    for i, site in enumerate(sites):
        region = "calibration" if i < count else "prediction"
        fields = {k: float(v[i]) if np.isfinite(v[i]) else None for k, v in series.items()}
        yield dict(size=size, site=int(site), region=region, **fields)


def compare(size, sample):
    near, far = interval(size, "calibration"), interval(size, "prediction")
    sites = np.concatenate((near, far))
    static, timing = model_columns(size, sites, sample["entropy"])
    entropy = sample["entropy"][sites]
    result, curves = evaluate(static, entropy, len(near))
    series = {"S": entropy, **{f"S_{k}": v for k, v in curves.items()}}
    rows = []
    for variant in variants():
        times = measure(size, sample, variant)[sites]
        scores, forecasts = evaluate(timing, times, len(near))
        rows.append(dict(size=size, **variant, **scores))
        if variant["primary"]:
            series.update({"t": times, **{f"t_{k}": v for k, v in forecasts.items()}})
    result.update(size=size, n_near=len(near), n_far=len(far))
    return result, rows, list(profile_rows(size, sites, len(near), series))
