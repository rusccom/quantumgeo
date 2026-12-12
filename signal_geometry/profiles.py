"""Evaluate the declared two-parameter fits on spatially disjoint receivers."""

import numpy as np

from geometry_prediction.prediction import evaluate, model_columns

from .detector import PRIMARY, VARIANTS, positions


def settings_row(index):
    epsilon, stride = VARIANTS[index]
    return {"epsilon": epsilon, "stride": stride, "primary": index == PRIMARY}


def finite(value):
    return float(value) if np.isfinite(value) else None


def channels(index, case, arrays):
    _, count = positions(case["size"])
    entropy = arrays[f"{index}_entropy"]
    yield "entropy", None, entropy, count
    for channel in ("point", "bond"):
        for i, series in enumerate(arrays[f"{index}_{channel}"]):
            yield channel, i, series[0], count


def homogeneous(index, case, arrays):
    size = case["size"]
    sites, _ = positions(size)
    entropy = np.zeros(size // 2 + 1)
    entropy[sites] = arrays[f"{index}_entropy"]
    static, timing = model_columns(size, sites, entropy)
    rows, detail = [], []
    for key, variant, observed, count in channels(index, case, arrays):
        models = static if key == "entropy" else {k: timing[k] for k in ("arc", "chord")}
        scores, curves = evaluate(models, observed, count)
        choice = settings_row(variant) if variant is not None else {"primary": True}
        row = dict(size=size, delta=case["delta"], channel=key, **choice, **scores)
        rows.append(row)
        if choice["primary"]:
            info = dict(size=size, delta=case["delta"], channel=key)
            detail.extend(predictions(info, observed, curves))
    return rows, detail


def predictions(info, observed, curves):
    sites, count = positions(info["size"])
    for i, site in enumerate(sites):
        section = "calibration" if i < count else "prediction"
        values = {name: finite(curve[i]) for name, curve in curves.items()}
        yield dict(**info, r=int(site), region=section, observed=finite(observed[i]), **values)
