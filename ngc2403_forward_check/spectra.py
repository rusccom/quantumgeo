"""Positive Gaussian line mixtures and channel-averaged matched estimators."""
import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import ndtr

from gqumond_kinematics_check.cube_velocity import parabolic_peak, peak_locations
from gqumond_kinematics_check.spectral_profile_check import fit_line
from ngc2403_forward_check.emission import line_centers


def channel_edges(axis):
    middle = (axis[:-1] + axis[1:]) / 2
    edges = np.r_[axis[0] - (middle[0] - axis[0]), middle, axis[-1] + (axis[-1] - middle[-1])]
    return np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])


def mixture_chunk(centers, weight, axis, width):
    lower, upper = channel_edges(axis)
    high = ndtr((upper[None, None, :] - centers[:, :, None]) / width)
    low = ndtr((lower[None, None, :] - centers[:, :, None]) / width)
    return np.einsum("ij,ijk->ik", weight, (high - low) / (upper - lower))


def projected_spectra(context, centers, weight, settings):
    blocks = [mixture_chunk(centers[start:start + 12], weight[start:start + 12],
                            context["axis"], settings["width_kms"])
              for start in range(0, len(centers), 12)]
    profiles = np.concatenate(blocks)
    if settings.get("extra_hanning", False):
        profiles = convolve1d(profiles, [.25, .5, .25], axis=1, mode="constant")
    profiles *= context["amplitude"][:, None] / profiles.max(axis=1)[:, None]
    return profiles, np.sum(weight * centers, axis=1)


def model_spectra(context, stamps, curve, settings):
    return projected_spectra(context, line_centers(stamps, curve), stamps["weight"], settings)


def fitted_profile(context, profile, peak):
    axis = context["axis"]
    keep = np.abs(axis - peak) <= 40
    initial = (peak, float(np.max(profile[keep])), float(np.median(np.abs(np.diff(axis)))))
    return fit_line((axis[keep], profile[keep]), initial, False)


def extract_models(context, profiles):
    means = np.sum(profiles * context["axis"], axis=1) / profiles.sum(axis=1)
    peak_indices = peak_locations(profiles, context["axis"], means)
    parabolic, _, _, valid = parabolic_peak(profiles, peak_indices, context["axis"])
    records = [fitted_profile(context, profile, peak) for profile, peak in zip(profiles, parabolic)]
    accepted = np.array([row["success"] and not row["bound_hit"] for row in records])
    if not np.all(accepted) or not np.all(valid):
        raise ValueError("A matched synthetic spectrum failed the original Gaussian/peak estimator")
    return {"gaussian": np.array([row["peak"] for row in records]), "parabolic": parabolic,
            "fitted_width": np.array([row["parameters"][2] for row in records])}


def evaluate_spectra(context, stamps, curve, settings):
    profiles, centroid = model_spectra(context, stamps, curve, settings)
    return extract_models(context, profiles) | {"centroid": centroid, "profiles": profiles}
