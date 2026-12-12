"""Exploratory diagnostics kept separate from the predeclared comparison."""

import numpy as np

from .measurements import PLAN, measure, trace_window
from .prediction import evaluate, interval, model_columns


def short_window(size, sample):
    near, far = interval(size, "calibration"), interval(size, "prediction")
    sites = np.concatenate((near, far))
    primary = dict(PLAN["primary"], stride=PLAN["step_divisor"])
    original = measure(size, sample, primary)[sites]
    short = measure(size, sample, dict(primary, window=0.5))[sites]
    _, models = model_columns(size, sites, sample["entropy"])
    scores, _ = evaluate(models, short, len(near))
    time, trace = trace_window(size, sample, primary)
    maxima = time[np.argmax(abs(trace[:, far]), axis=0)]
    deviation = abs(short - original)
    return dict(winner=scores["winner"], window=0.5,
                max_time_change=float(deviation.max()) if np.isfinite(deviation).all() else None,
                far_peaks_after_L_minus_r=int(np.count_nonzero(maxima > size - far)))


def peak_record(time, trace, site, arrival):
    amplitude = np.abs(trace[:, site])
    ratio = amplitude / amplitude.max()
    maxima = (ratio[1:-1] > ratio[:-2]) & (ratio[1:-1] > ratio[2:])
    peaks = np.flatnonzero(maxima & (ratio[1:-1] > 0.01)) + 1
    if not len(peaks):
        raise ArithmeticError("No resolved peak in the diagnostic trace")
    first = peaks[0]
    return dict(site=int(site), first_peak_time=float(time[first]), first_peak_fraction=float(ratio[first]),
                maximum_time=float(time[ratio.argmax()]), crossing_time=float(arrival[site]))


def exceptions(size, sample, rows):
    details = []
    for row in rows:
        if row["winner"] != "chord":
            continue
        time, trace = trace_window(size, sample, row)
        arrival = measure(size, sample, row)
        keys = ("size", "probe", "reference", "fraction", "window", "stride")
        config = {k: row[k] for k in keys}
        for site in interval(size, "calibration"):
            details.append(dict(config, **peak_record(time, trace, site, arrival)))
    return details
