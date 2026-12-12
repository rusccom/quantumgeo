import numpy as np

from xxz_tomography.tomography import v_bethe


def unfold(values):
    return np.concatenate((values, values[..., -2:0:-1]), axis=-1)


def bond_response(point):
    ring = unfold(point)
    bond = (2 * ring + np.roll(ring, 1, axis=1) + np.roll(ring, -1, axis=1)) / 4
    return bond[:, :point.shape[1]]


def window_trace(time, trace, model, window):
    size, delta = model
    end = window * size / v_bethe(delta)
    stop = np.searchsorted(time, end)
    weight = (end - time[stop - 1]) / (time[stop] - time[stop - 1])
    endpoint = (1 - weight) * trace[stop - 1] + weight * trace[stop]
    return np.append(time[:stop], end), np.vstack((trace[:stop], endpoint))


def crossings(time, absolute, levels):
    hit = absolute >= levels
    index = np.argmax(hit, axis=0)
    col = np.arange(len(index))
    after = np.maximum(1, index)
    low, high = absolute[after - 1, col], absolute[after, col]
    fraction = np.zeros_like(low)
    valid = hit.any(axis=0) & (levels > 1e-12) & (high > low)
    np.divide(levels - low, high - low, out=fraction, where=valid)
    result = np.where(valid, time[after - 1] + fraction * (time[after] - time[after - 1]), np.nan)
    result[0] = 0.
    return result


def arrivals(time, trace, fraction, reference):
    absolute = np.abs(trace)
    peak = absolute.max(axis=0)
    scale = peak if reference == "local" else np.full_like(peak, peak[2])
    return crossings(time, absolute, fraction * scale), peak


def time_ratio(arrival):
    half = len(arrival) - 1
    quarter, opposite = arrival[half // 2], arrival[half]
    if not np.all(np.isfinite([quarter, opposite])) or quarter <= 0:
        return None
    return float(opposite / quarter)


def front_fit(arrival):
    size = 2 * (len(arrival) - 1)
    radii = np.arange(max(2, (size + 7) // 8), 3 * size // 8 + 1)
    times = arrival[radii]
    if not np.all(np.isfinite(times)):
        return None, None
    design = np.column_stack((radii, np.ones_like(radii)))
    coefficients = np.linalg.lstsq(design, times, rcond=None)[0]
    slope = coefficients[0]
    rms = np.sqrt(np.mean((design @ coefficients - times) ** 2))
    return (float(1 / slope) if slope > 0 else None), float(rms)
