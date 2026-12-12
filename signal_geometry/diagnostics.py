"""Descriptive checks that never replace observations in the primary comparison."""

import numpy as np

from .acquisition import exchanges
from .detector import DETECTOR, PLAN, PRIMARY, scan
from .inhomogeneous import traces
from .profiles import finite
from .transport import PROBES

GAP = .05


def far(rows):
    return [r for r in rows if r["mode"] == 1 and not r["calibration_radius"]]


def path_errors(rows):
    measured = [r for r in rows if r["observed"] is not None and r["weighted"] is not None]
    result = dict(total=len(rows), recorded=len(measured))
    if measured:
        errors = np.array([r["observed"] - r["weighted"] for r in measured])
        result.update(median_absolute=float(np.median(abs(errors))), rmse=float(np.sqrt(np.mean(errors**2))))
    return result


def path_groups(rows):
    selected = far(rows)
    for channel in PROBES:
        items = [r for r in selected if r["channel"] == channel]
        close = path_errors([r for r in items if r["path_gap"] <= GAP])
        other = path_errors([r for r in items if r["path_gap"] > GAP])
        yield dict(channel=channel, close=close, other=other)


def extend(row):
    end = PLAN["transport"]["end_over_L"] * row["size"]
    couplings = exchanges(row["size"], row["mode"], row["amplitude"])
    step = DETECTOR["time_step"]
    time = np.arange(round(2 * end / step) + 1) * step
    signal = traces(couplings, time)[row["channel"]][:, [row["r"]]]
    measured = scan(time, signal)[PRIMARY, 0, 0]
    if np.isfinite(measured) and measured + 1.5 * step <= end:
        raise ArithmeticError("Confirmed peak already in original window")
    return dict(**row, original_end=end, extended_end=2 * end, extended_peak_time=finite(measured))


def supplemental(rows):
    return {
        "note": "Дополнительный анализ после основного сравнения. Группировка по точкам, без изменения "
                "критерия. Пропуски не заполняются. Ошибки времени даны в ℏ/J₀.",
        "illustration": [r for r in far(rows) if r["size"] == 192 and r["amplitude"] == .6 and abs(r["r"]) == 72],
        "close": "Модуль разности двух сумм 1/J, делённый на их сумму, не больше выбранного порога.",
        "path_gap_threshold": GAP, "by_path_gap": list(path_groups(rows)),
        "extended": [extend(r) for r in far(rows) if r["observed"] is None],
    }
