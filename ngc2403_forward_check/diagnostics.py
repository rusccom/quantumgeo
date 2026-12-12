"""Identical nominal-ring summaries without independent-pixel significance claims."""
import numpy as np

from gqumond_kinematics_check.map_loader import default_geometry, default_selection
from gqumond_kinematics_check.ring_fit import analyze_ring
from gqumond_kinematics_check.ring_geometry import disk_coordinates, prepare_rings
from ngc2403_forward_check.control import sample_weights


def point_stamps(context):
    sky = {key: context["sky"][key][context["indices"]] for key in ("east", "north")}
    coordinates = disk_coordinates(sky, context["theory"])
    return {"radius": coordinates["radius"][:, None] * 3.16e3 / 206264.80624709636,
            "cosine": np.cos(coordinates["theta"][:, None]), "theta": coordinates["theta"][:, None],
            "weight": np.ones((len(context["indices"]), 1))}


def ring_values(context, velocity):
    values = np.full_like(context["sky"]["velocity"], np.nan)
    values[context["indices"]] = velocity
    sky = context["sky"] | {"velocity": values}
    rings = prepare_rings(sky, default_selection(sky), default_geometry())
    rows = [analyze_ring(ring, default_geometry(), {"fit_tilt": False}) for ring in rings]
    return {row["ring_index"]: {"radius_kpc": row["radius_arcsec"] * 3.16e3 / 206264.80624709636,
                                 "c1_kms": row["circular"]["coefficients_kms"]["c1"],
                                 "circular_residual_rms_kms": row["circular"]["sector_balanced_residual_rms_kms"],
                                 "pixels": row["pixel_count"]}
            for row in rows if row["status"] == "ok"}


def comparison(context, predicted, intrinsic):
    observed = ring_values(context, context["observed"])
    modeled = ring_values(context, predicted["gaussian"])
    direct = ring_values(context, intrinsic["gaussian"])
    rows = [{"ring_index": index, **observed[index], "model_c1_kms": modeled[index]["c1_kms"],
             "intrinsic_c1_kms": direct[index]["c1_kms"],
             "model_minus_observed_kms": modeled[index]["c1_kms"] - observed[index]["c1_kms"],
             "beam_shift_kms": modeled[index]["c1_kms"] - direct[index]["c1_kms"]} for index in observed]
    residual = predicted["gaussian"] - context["observed"]
    return {"rings": rows, "sector_balanced_los_rms_kms": float(np.sqrt(np.average(residual**2, weights=sample_weights(context)))),
            "max_abs_ring_beam_shift_kms": max(abs(row["beam_shift_kms"]) for row in rows),
            "max_abs_sample_beam_shift_kms": float(np.max(np.abs(predicted["gaussian"] - intrinsic["gaussian"]))),
            "residual_changes_sign": min(row["model_minus_observed_kms"] for row in rows) < 0 < max(row["model_minus_observed_kms"] for row in rows)}
