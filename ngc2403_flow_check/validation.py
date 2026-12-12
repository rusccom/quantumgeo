"""Contiguous angular holdouts, with a gap and measured beam separation."""
import numpy as np
from scipy.spatial.distance import cdist

from gqumond_kinematics_check.map_loader import default_geometry
from gqumond_kinematics_check.ring_geometry import disk_coordinates, sector_indices
from ngc2403_flow_check.basis import line_field, subset_stamps
from ngc2403_flow_check.fitting import solve


def angular_folds(context, offset):
    coordinates = disk_coordinates(context["sky"], default_geometry())
    sector = sector_indices(coordinates["theta"][context["indices"]], 24)
    shifted = (sector - offset) % 24
    return [{"test": (shifted // 4 == index),
             "train": ~np.isin(shifted, np.arange(4 * index - 1, 4 * index + 5) % 24),
             "index": index, "offset_sectors": offset} for index in range(6)]


def beam_positions(context):
    beam = context["sky"]["beam"]
    east, north = (context["sky"][key][context["indices"]] for key in ("east", "north"))
    angle = np.deg2rad(beam["pa_deg"])
    return np.column_stack(((east * np.sin(angle) + north * np.cos(angle)) / beam["major_arcsec"],
                            (east * np.cos(angle) - north * np.sin(angle)) / beam["minor_arcsec"]))


def fold_diagnostics(context, problem, fold):
    train, test = fold["train"], fold["test"]
    positions = beam_positions(context)
    radius = np.sum(problem["stamps"]["weight"] * problem["stamps"]["radius"], axis=1)
    train_range = [float(radius[train].min()), float(radius[train].max())]
    outside = (radius[test] < train_range[0]) | (radius[test] > train_range[1])
    return {"fold": fold["index"], "offset_sectors": fold["offset_sectors"],
            "train_count": int(train.sum()), "test_count": int(test.sum()),
            "min_train_test_beam_fwhm": float(cdist(positions[train], positions[test]).min()),
            "train_radius_nominal_kpc": train_range,
            "test_radius_nominal_kpc": [float(radius[test].min()), float(radius[test].max())],
            "test_outside_train_radius_count": int(outside.sum())}


def heldout_field(context, problem, spec, offset):
    centers = np.empty_like(problem["stamps"]["radius"])
    records, fold_index = [], np.empty(len(context["observed"]), dtype=int)
    for fold in angular_folds(context, offset):
        solution = solve(context, problem, spec, fold["train"])
        stamps = subset_stamps(problem["stamps"], fold["test"])
        centers[fold["test"]] = line_field(context, stamps, spec, solution)
        fold_index[fold["test"]] = fold["index"]
        records.append(fold_diagnostics(context, problem, fold) | {"solution": solution})
    return centers, records, fold_index
