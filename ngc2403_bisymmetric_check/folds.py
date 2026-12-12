"""Nominal angular quadrants with a one-sector gap and physical beam separation."""
import numpy as np

from gqumond_kinematics_check.ring_geometry import sector_indices


def fold_masks(context, index):
    sector = sector_indices(context["nominal_theta"], 24)
    test = sector // 6 == index
    excluded = np.arange(6 * index - 1, 6 * index + 7) % 24
    return ~np.isin(sector, excluded), test


def beam_positions(context):
    beam = context["sky"]["beam"]
    east, north = (context["sky"][key][context["indices"]] for key in ("east", "north"))
    angle = np.deg2rad(beam["pa_deg"])
    return np.column_stack(((east * np.sin(angle) + north * np.cos(angle)) / beam["major_arcsec"],
                            (east * np.cos(angle) - north * np.sin(angle)) / beam["minor_arcsec"]))


def fold_diagnostics(context, train, test):
    positions = beam_positions(context)
    difference = positions[train, None, :] - positions[None, test, :]
    minimum = float(np.sqrt(np.sum(difference**2, axis=2)).min())
    return {"train_count": int(train.sum()), "test_count": int(test.sum()),
            "gap_count": int((~train & ~test).sum()), "gap_sectors_each_side": 1,
            "gap_angle_deg_each_side": 15., "min_train_test_beam_fwhm": minimum,
            "separation_convention": "Sky separation in elliptical restoring-beam FWHM coordinates."}
