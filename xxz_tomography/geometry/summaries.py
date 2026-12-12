import numpy as np

from xxz_tomography.tomography import v_bethe

from .arrival import arrivals, bond_response, front_fit, time_ratio, window_trace
from .distances import candidate_lengths, geometry_statistics, shape_rms
from .settings import FRACTIONS, PRIMARY, WINDOWS
from .wave import fundamental_mode


def finite_value(value):
    return float(value) if np.isfinite(value) else None


def row_for_arrivals(indices, times, model, setting):
    size, delta = model
    fraction, window, reference = setting
    velocity, fit_error = front_fit(times)
    return dict(size=size, delta=delta, peak_reference=reference, fraction=fraction, window=window,
                time_quarter=finite_value(times[size // 4]), time_half=finite_value(times[-1]),
                time_ratio=time_ratio(times), velocity=velocity, fit_time_rms=fit_error,
                unresolved_distances=int(np.isnan(times[1:]).sum()), window_samples=indices)


def settings_rows(time, bond, model):
    settings = [(p, w, "local") for p in FRACTIONS for w in WINDOWS]
    settings += [(p, PRIMARY[1], "r2") for p in (0.01, 0.025, 0.05)]
    rows = []
    for fraction, window, reference in settings:
        t, signal = window_trace(time, bond, model, window)
        values, _ = arrivals(t, signal, fraction, reference)
        rows.append(row_for_arrivals(len(t), values, model, (fraction, window, reference)))
    return rows


def primary_data(data, model):
    time, point = data["time"], data["point_chi"]
    bond = bond_response(point)
    arrival, peak = arrivals(*window_trace(time, bond, model, PRIMARY[1]), PRIMARY[0], "local")
    point_arrival, point_peak = arrivals(*window_trace(time, point, model, PRIMARY[1]), PRIMARY[0], "local")
    coarse, _ = arrivals(*window_trace(time[::2], bond[::2], model, PRIMARY[1]), PRIMARY[0], "local")
    controls = dict(step_ratio_change=abs(time_ratio(coarse) - time_ratio(arrival)),
                    step_max_time_change=float(np.max(np.abs(coarse - arrival))),
                    point_time_ratio=time_ratio(point_arrival), point_antipode_peak=float(point_peak[-1]))
    return arrival, peak, controls, settings_rows(time, bond, model)


def profile_rows(model, data, lengths, arrival, peak):
    rows = []
    for r, entropy in enumerate(data["entropy"]):
        reference = {key + "_normalized": float(curve[r]) for key, curve in lengths.items()}
        rows.append(dict(size=model[0], delta=model[1], separation=r, entropy_nats=float(entropy),
                         time_jinv=float(arrival[r]), bond_peak=float(peak[r])) | reference)
    return rows


def model_row(model, lengths, arrival, sensitivity):
    size, delta = model
    ratios = [row["time_ratio"] for row in sensitivity if row["peak_reference"] == "local"]
    velocity, fit_error = front_fit(arrival)
    return dict(size=size, delta=delta, entropy_ratio=float(lengths["entropy"][-1]),
                time_ratio=time_ratio(arrival), time_quarter=float(arrival[size // 4]),
                time_half=float(arrival[-1]), time_ratio_low=min(ratios), time_ratio_high=max(ratios),
                front_velocity=velocity, bethe_velocity=float(v_bethe(delta)), fit_time_rms=fit_error,
                entropy_arc_rms=shape_rms(lengths["entropy"], lengths["arc"]),
                entropy_chord_rms=shape_rms(lengths["entropy"], lengths["chord"]),
                time_arc_rms=shape_rms(lengths["arrival"], lengths["arc"]),
                time_chord_rms=shape_rms(lengths["arrival"], lengths["chord"]))


def case_tables(data):
    model = int(data["size"]), float(data["delta"])
    arrival, peak, controls, sensitivity = primary_data(data, model)
    lengths = candidate_lengths(data["entropy"], arrival)
    geometry = [dict(size=model[0], delta=model[1], metric=name) | geometry_statistics(curve)
                for name, curve in lengths.items()]
    summary = model_row(model, lengths, arrival, sensitivity) | controls | fundamental_mode(data)
    return dict(models=[summary], geometry=geometry, sensitivity=sensitivity,
                profiles=profile_rows(model, data, lengths, arrival, peak))
