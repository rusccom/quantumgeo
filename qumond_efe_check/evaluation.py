"""Field sensitivity, numerical convergence and published benchmark calculations."""
import numpy as np

from quadrupole import prediction


def field_grid(external):
    limits = external["formal_3sigma_range_m_s2"]
    special = external["primary_range_m_s2"] + [external["mean_m_s2"]]
    scaled = np.r_[np.linspace(*limits, 61), special] * 1e10
    return (np.unique(np.round(scaled, 12)) / 1e10).tolist()


def field_scan(a0, gm, external, vertical=0.0):
    options = {"vertical_newtonian_m_s2": vertical}
    return [prediction(a0, value, gm, options) for value in field_grid(external)]


def numerical_convergence(a0, ge, gm):
    settings = [(16, 100), (32, 30), (32, 100), (32, 300), (64, 100), (64, 300)]
    rows = [prediction(a0, ge, gm, {"order": order, "cutoff": cutoff})
            for order, cutoff in settings]
    reference = rows[-1]["Q2_s2"]
    for row in rows:
        row["relative_difference_from_order64_cutoff300"] = abs(row["Q2_s2"] / reference - 1)
    return rows


def literature_benchmarks(sources, gm):
    rows = []
    for entry in sources["benchmarks"]["hees2016_nu2"]:
        row = prediction(entry["a0_m_s2"], entry["ge_m_s2"], gm)
        row.update({"published_minus_q": entry["minus_q"], "published_Q2_s2": entry["Q2_s2"]})
        row["Q2_difference_s2"] = row["Q2_s2"] - entry["Q2_s2"]
        row["agrees_at_published_precision"] = abs(row["Q2_difference_s2"]) < 0.5e-27
        rows.append(row)
    return rows


def interval_summary(rows, limits):
    selected = [row for row in rows if limits[0] <= row["g_external_m_s2"] <= limits[1]]
    values = [row["Q2_s2"] for row in selected]
    return {"g_external_range_m_s2": limits, "Q2_min_s2": min(values),
            "Q2_max_s2": max(values), "sample_count": len(values),
            "monotone_increasing_on_grid": bool(np.all(np.diff(values) > 0))}


def field_summaries(scans, ranges):
    return {mapping: {name: interval_summary(rows, limits) for name, limits in ranges.items()}
            for mapping, rows in scans.items()}


def observations(sources):
    labels = {"hees2014": "Cassini 2014", "park2026": "Cassini 2026"}
    return [{"id": key, "label": label, "Q2_s2": sources["cassini"][key]["mean_s2"],
             "sigma_s2": sources["cassini"][key]["sigma_s2"]} for key, label in labels.items()]


def comparison(observation, nominal, limits):
    center, sigma = observation["Q2_s2"], observation["sigma_s2"]
    upper = center + 3 * sigma
    minimum = limits["Q2_min_s2"]
    return {"observation_id": observation["id"], "observed_Q2_s2": center,
            "quoted_sigma_s2": sigma, "observed_plus_3sigma_s2": upper,
            "predicted_nominal_s2": nominal["Q2_s2"], "predicted_primary_min_s2": minimum,
            "conditional_nominal_offset_in_quoted_sigma": (nominal["Q2_s2"] - center) / sigma,
            "conditional_min_offset_in_quoted_sigma": (minimum - center) / sigma,
            "primary_min_divided_by_upper_3sigma": minimum / upper,
            "primary_range_above_plus_3sigma": minimum > upper}


def scale_sensitivity(a0, ge, gm):
    rows = [prediction(a0 * ratio, ge, gm) for ratio in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)]
    for row in rows:
        row["a0_ratio_to_sparc_fit"] = row["a0_m_s2"] / a0
    return rows
