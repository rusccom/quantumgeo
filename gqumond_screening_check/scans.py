"""Parameter sensitivities and conditional Cassini boundaries, not a parameter posterior."""
import numpy as np
from scipy.optimize import brentq

from qumond_efe_check.quadrupole import newtonian_external
from screened_quadrupole import prediction


def field_parameters(parameters, external):
    changed = dict(parameters)
    changed["g_external_m_s2"] = external
    changed["eN"] = float(newtonian_external(external / parameters["a0_m_s2"]))
    return changed


def length_scan(parameters):
    lengths = np.unique(np.r_[0, np.logspace(-4, 1, 51), 0.01, 0.03, 0.1, 0.3, 1])
    return [prediction(float(length), parameters) for length in lengths]


def cassini_boundary(parameters, sigma_level=3):
    observed = parameters["cassini"]
    target = observed["mean_s2"] + sigma_level * observed["sigma_s2"]
    def residual(log_length):
        return (prediction(10 ** log_length, parameters)["Q2_s2"] - target) / 1e-27
    log_length = brentq(residual, -3, 1, xtol=1e-8)
    return {"sigma_level": sigma_level, "ell_pc": 10 ** log_length,
            "target_Q2_s2": target, "g_external_m_s2": parameters["g_external_m_s2"],
            "meaning": "Crossing of quoted Cassini upper interval at fixed model and calibration; not a measured length."}


def field_sensitivity(parameters):
    low, high = parameters["physical_external_range_m_s2"]
    fields = np.unique(np.r_[np.linspace(low, high, 13), parameters["g_external_m_s2"]])
    rows = []
    for external in fields:
        changed = field_parameters(parameters, external)
        row = cassini_boundary(changed)
        row["Q2_at_ell_0_1_pc_s2"] = prediction(0.1, changed)["Q2_s2"]
        rows.append(row)
    return rows


def convergence(parameters):
    settings = [(96, 30), (192, 100), (384, 300)]
    rows = []
    for length in (0, 0.03, 0.1, 0.3, 1.0):
        current = [prediction(length, parameters, {"order": order, "v_max": cutoff})
                   for order, cutoff in settings]
        for row in current:
            row["relative_difference_from_finest"] = abs(row["Q2_s2"] / current[-1]["Q2_s2"] - 1)
        rows.extend(current)
    return rows
