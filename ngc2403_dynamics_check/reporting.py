"""Numerical evidence in JSON and CSV without modifying source results."""
import csv
import json

import numpy as np

from ngc2403_dynamics_check.inputs import OUTPUT


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(name, value):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / name).write_text(json.dumps(value, indent=2, default=serializable), encoding="utf-8")


def write_csv(name, rows):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(result):
    rows = [{"case": label, **record["pattern_minimum"], **record["sound_speed_cases"]["10.0"]}
            for label, record in result["cases"].items()]
    return {"status": "completed", "cases": rows, "verification": verification(result),
            "meaning": "Nonzero minimized curl is incompatible with an exact smooth, steady, inviscid barotropic interpretation of that fixed velocity field in any conservative force. Axisymmetric-guide continuity is a separate conditional diagnostic, independent of pattern speed.",
            "limits": result["scope"]["limits"], "source_hashes": result["source_hashes"]}


def verification(result):
    checks = [row for case in result["force_derivative_checks"].values() for row in case["records"] if row["radial_step_kpc"] == .00025]
    sensitivity = result["sensitivity"]
    grid_change = [abs(case["grid_convergence"][0]["diagnostics"]["normalized_curl_rms"] / case["grid_convergence"][-1]["diagnostics"]["normalized_curl_rms"] - 1)
                   for case in sensitivity.values()]
    smoothing = {name: [min(row["pattern"]["normalized_curl_rms_at_minimum"] for row in case["velocity_smoothing"]),
                        max(row["pattern"]["normalized_curl_rms_at_minimum"] for row in case["velocity_smoothing"])] for name, case in sensitivity.items()}
    pressure = [max(row["normalized_curl_rms"] for row in case["sound_speed_cases"].values()) - min(row["normalized_curl_rms"] for row in case["sound_speed_cases"].values())
                for case in result["cases"].values()]
    return {"max_normalized_finite_force_derivative_error": max(row["max_normalized_curl_error"] for row in checks),
            "max_relative_curl_change_grid96x128_to384x512": max(grid_change),
            "pressure_cs8to12_max_change_normalized_curl": max(pressure),
            "velocity_smoothing_range_normalized_curl": smoothing, "analytic_controls": result["analytic_controls"]}
