"""Restoring-beam covariance and empirical spatial-pair diagnostics."""
import numpy as np
from scipy.optimize import nnls

from gqumond_kinematics_check.map_loader import beam_parameters
from ngc2403_noise_check.config import BINS


def spatial_geometry(context, positions):
    beam = beam_parameters(context["region"]["header"])
    de = positions[:, None, 0] - positions[None, :, 0]
    dn = positions[:, None, 1] - positions[None, :, 1]
    angle = np.deg2rad(beam["pa_deg"])
    major, minor = de * np.sin(angle) + dn * np.cos(angle), de * np.cos(angle) - dn * np.sin(angle)
    radius2 = (major / beam["major_arcsec"])**2 + (minor / beam["minor_arcsec"])**2
    distance = np.hypot(de, dn)
    pairs = [np.where(np.triu((distance > low) & (distance <= high), 1)) for low, high in BINS]
    return {"beam": beam, "beam_covariance": np.exp(-2*np.log(2)*radius2), "pairs": pairs}


def pair_record(values, mask, pair, covariance):
    i, j = pair
    paired = mask[i] & mask[j]
    left, right = values[i][paired], values[j][paired]
    correlation = np.sum(left*right) / np.sqrt(np.sum(left*left)*np.sum(right*right))
    return {"spatial_pairs": len(i), "pixel_channel_products": int(paired.sum()),
            "distinct_channels": int(np.any(paired, axis=0).sum()), "correlation": float(correlation),
            "beam_prediction": float(np.average(covariance[i, j], weights=paired.sum(axis=1)))}


def spatial_covariance(values, mask, geometry):
    records = [pair_record(values, mask, pair, geometry["beam_covariance"]) | {"distance_arcsec": list(bounds)}
               for pair, bounds in zip(geometry["pairs"], BINS)]
    design = np.array([[row["beam_prediction"], 1.] for row in records])
    coefficients, _ = nnls(design, np.array([row["correlation"] for row in records]))
    coefficients *= min(1., .95 / max(float(coefficients.sum()), 1e-12))
    beam_weight, coherent = coefficients
    covariance = beam_weight * geometry["beam_covariance"] + coherent
    covariance += (1 - beam_weight - coherent) * np.eye(len(covariance))
    for row in records:
        row["model_prediction"] = float(beam_weight * row["beam_prediction"] + coherent)
    return covariance, {"pairs": records, "beam_weight": float(beam_weight), "coherent_fraction": float(coherent),
                        "max_absolute_binned_correlation_residual": max(abs(row["correlation"]-row["model_prediction"]) for row in records),
                        "nugget_fraction": float(1 - coefficients.sum()), "fit_weighting": "Equal distance-bin weights; descriptive NNLS, not inverse-variance likelihood"}
