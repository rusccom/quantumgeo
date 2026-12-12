"""Fixed sky selections and nominal azimuth sectors for velocity-field rings.

East/north and ring edges use arcsec; PA is east of north. Caller fixes the
center and systemic velocity. Ring membership never changes during a tilt fit.
"""
import numpy as np


def disk_coordinates(sky, geometry):
    inclination, pa = np.deg2rad([geometry["inclination_deg"], geometry["pa_deg"]])
    east, north = np.asarray(sky["east"]), np.asarray(sky["north"])
    major = east * np.sin(pa) + north * np.cos(pa)
    minor = (east * np.cos(pa) - north * np.sin(pa)) / np.cos(inclination)
    return {"radius": np.hypot(major, minor), "theta": np.arctan2(minor, major)}


def sector_indices(theta, count):
    return np.floor((np.asarray(theta) % (2 * np.pi)) * count / (2 * np.pi)).astype(int) % count


def valid_selection(sky, selection):
    mask = np.asarray(selection["mask"], dtype=bool).copy()
    for key in ("east", "north", "velocity"):
        mask &= np.isfinite(sky[key])
    return mask


def ring_record(sky, coordinates, selection, specification):
    index, mask = specification
    edges = np.asarray(selection["edges"])
    mask = mask & (coordinates["radius"] >= edges[index]) & (coordinates["radius"] < edges[index + 1])
    positions = np.flatnonzero(mask.ravel())
    record = {key: np.asarray(sky[key]).ravel()[positions] for key in ("east", "north", "velocity")}
    theta = coordinates["theta"].ravel()[positions]
    count = selection.get("sector_count", 24)
    return record | {"flat_indices": positions, "sector": sector_indices(theta, count),
                     "nominal_theta": theta, "sector_count": count, "ring_index": index,
                     "radius_inner_arcsec": float(edges[index]), "radius_outer_arcsec": float(edges[index + 1]),
                     "radius_arcsec": float((edges[index] + edges[index + 1]) / 2)}


def prepare_rings(sky, selection, geometry):
    edges = np.asarray(selection["edges"])
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("Ring edges must be a strictly increasing one-dimensional array")
    coordinates = disk_coordinates(sky, geometry)
    mask = valid_selection(sky, selection)
    return [ring_record(sky, coordinates, selection, (index, mask))
            for index in range(len(edges) - 1)]


def sector_weights(ring):
    count = np.bincount(ring["sector"], minlength=ring["sector_count"])
    return 1 / count[ring["sector"]]


def sector_means(values, ring):
    count = np.bincount(ring["sector"], minlength=ring["sector_count"])
    total = np.bincount(ring["sector"], weights=values, minlength=ring["sector_count"])
    return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)
