"""A smooth empirical circular curve as a conditional observational control."""
import numpy as np

from gqumond_kinematics_check.map_loader import default_geometry
from gqumond_kinematics_check.ring_geometry import disk_coordinates, sector_indices


def sample_weights(context):
    sky, indices = context["sky"], context["indices"]
    coordinates = disk_coordinates(sky, default_geometry())
    rings = np.floor((coordinates["radius"][indices] - 20) / 20).astype(int)
    sectors = sector_indices(coordinates["theta"][indices], 24)
    keys = 24 * rings + sectors
    counts = np.bincount(keys)
    return 1 / counts[keys]


def control_design(stamps, knots):
    basis = np.eye(len(knots))
    columns = [np.sum(stamps["weight"] * stamps["cosine"]
                      * np.interp(stamps["radius"], knots, row), axis=1) for row in basis]
    return np.array(columns).T


def control_knots(context):
    sky = {key: context["sky"][key][context["indices"]] for key in ("east", "north")}
    radius = disk_coordinates(sky, context["theory"])["radius"] * 3.16e3 / 206264.80624709636
    return np.linspace(radius.min(), radius.max(), 8)


def fit_control(context, stamps):
    knots = control_knots(context)
    design = control_design(stamps, knots)
    weight = np.sqrt(sample_weights(context))
    target = context["observed"] - context["theory"]["systemic_kms"]
    values, _, rank, singular = np.linalg.lstsq(design * weight[:, None], target * weight, rcond=None)
    if rank != len(knots) or np.any(values <= 0):
        raise ValueError("Empirical control is rank-deficient or has a nonpositive speed")
    return context["theory"] | {"radius": knots, "amplitude": values,
                                "fit_rank": int(rank), "condition": float(singular[0] / singular[-1]),
                                "fit_convention": "Sector-balanced linear beam-centroid fit to observed Gaussian peaks; final Gaussian extraction is evaluated separately"}
