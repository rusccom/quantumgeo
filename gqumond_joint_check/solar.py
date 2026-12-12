"""Conditional Cassini prediction, recalibrating eN when a0 changes."""
import numpy as np

from gqumond_screening_check.screened_quadrupole import prediction
from qumond_efe_check.quadrupole import newtonian_external


def parameters(base, scale, external=None, disk=False):
    a0 = scale * 1e-10
    ge = base["g_external_m_s2"] if external is None else external
    vertical = 2 * np.pi * base["solar_gm_m3_s2"] * 47 / base["parsec_m"] ** 2 if disk else 0.
    return base | {"a0_m_s2": a0, "g_external_m_s2": ge,
                   "r_mond_m": np.sqrt(base["solar_gm_m3_s2"] / a0),
                   "eN": float(newtonian_external(ge / a0, vertical / a0))}


def evaluate(base, scale, length_pc, options=None):
    options = options or {}
    values = parameters(base, scale, options.get("external"), options.get("disk", False))
    quadrature = {"order": options.get("order", 96), "v_max": options.get("v_max", 100.)}
    result = prediction(length_pc, values, quadrature)
    pull = (result["Q2_s2"] - base["cassini"]["mean_s2"]) / base["cassini"]["sigma_s2"]
    return result | {"quoted_cassini_pull": float(pull), "solar_chi2": float(pull * pull),
                     "eN": values["eN"], "g_external_m_s2": values["g_external_m_s2"],
                     "disk_mapping": options.get("disk", False)}


def sensitivity(base, scale, length_pc):
    variants = [{"external": value} for value in base["physical_external_range_m_s2"]]
    variants += [{"disk": True}, {"order": 384, "v_max": 300.}]
    return [evaluate(base, scale, length_pc, variant) for variant in variants]
