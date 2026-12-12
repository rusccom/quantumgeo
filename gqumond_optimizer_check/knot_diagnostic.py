"""Reconstruct the old DDO154 interpolation kink near its final inclination."""
import json

import numpy as np

from gqumond_disk_check.evaluation import model_data
from gqumond_disk_check.nuisance_bank import build_bank, default_angles
from gqumond_disk_check.nuisance_likelihood import data_residual
from gqumond_optimizer_check.inputs import ROOT


def knot_input():
    saved = json.loads((ROOT / "gqumond_disk_check/results/nuisance_fit.json").read_text())
    initial = saved["nominal"]["galaxies"][0]["parameters"]["inclination"]
    final = saved["final"]["galaxies"][0]["parameters"]["inclination"]
    data = model_data("DDO154")
    angles = np.unique(np.r_[default_angles(data), np.clip(initial + np.arange(-4, 5) * .3, 15, 87)])
    nearest = int(np.argmin(np.abs(angles - final)))
    return saved["final"], data, angles[max(0, nearest - 1):nearest + 2]


def local_objective(values, bank, options):
    residual = data_residual(values[0], values[1:5], bank, options)
    return float(residual @ residual + values[1:5] @ values[1:5])


def step_records(values, bank, options, steps):
    baseline = local_objective(values, bank, options)
    rows = []
    for step in steps:
        changed = values.copy()
        changed[3] += step
        result = local_objective(changed, bank, options)
        rows.append({"step_inclination_pull": float(step), "step_deg": float(3 * step),
                     "objective_change": result - baseline,
                     "one_sided_derivative": (result - baseline) / step})
    return {"baseline_ddo_data_plus_prior": baseline, "rows": rows}


def run(grid):
    reference, data, angles = knot_input()
    bank = build_bank(data, grid, angles)
    values = np.asarray(reference["values"])
    final = reference["galaxies"][0]["parameters"]["inclination"]
    scipy_step = values[3] * 1e-4
    steps = [-.001, -.0001, -.00001, .00001, .0001, .001, scipy_step]
    return {"old_bank_angles_deg": angles, "final_inclination_deg": final,
            "distance_to_nearest_knot_deg": float(np.min(np.abs(angles - final))),
            "old_scipy_relative_step_in_deg": float(3 * scipy_step),
            "interpolated": step_records(values, bank, {}, steps),
            "direct_screened": step_records(values, bank, {"direct": True, "screened": True}, [-.001, .001]),
            "interpretation": "The original relative finite-difference step crosses a piecewise-linear potential-bank knot; a high reported gradient and small trust-region step do not by themselves imply a large remaining improvement."}
