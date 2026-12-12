"""Short-lag estimation with an explicitly positive Toeplitz covariance."""
import numpy as np
from scipy.linalg import toeplitz


def lag_record(values, mask, lag):
    left, right = values[:, :-lag], values[:, lag:]
    paired = mask[:, :-lag] & mask[:, lag:]
    x, y = left[paired], right[paired]
    correlation = np.sum(x * y) / np.sqrt(np.sum(x*x) * np.sum(y*y))
    return {"lag": lag, "correlation": float(correlation), "pixel_channel_pairs": int(paired.sum()),
            "distinct_channel_pairs": int(np.any(paired, axis=0).sum()), "sightlines": int(np.any(paired, axis=1).sum())}


def spectral_covariance(values, mask):
    records = [lag_record(values, mask, lag) for lag in (1, 2, 3, 4, 5, 8, 12)]
    first = np.zeros(values.shape[1])
    first[0], first[1:5] = 1., np.clip([record["correlation"] for record in records[:4]], -.95, .95)
    raw = toeplitz(first)
    minimum = float(np.linalg.eigvalsh(raw)[0])
    shrinkage = max(.1, (1e-6 - minimum) / (1 - minimum)) if minimum < 1e-6 else .1
    covariance = (1 - shrinkage) * raw + shrinkage * np.eye(len(raw))
    return covariance, {"lags": records, "raw_minimum_eigenvalue": minimum, "shrinkage": shrinkage,
                        "retained_max_lag": 4, "modeled_lag1": float(covariance[0, 1])}


def channel_support(mask, covariance):
    counts = mask.sum(axis=1)
    denominator = np.sum((mask @ (covariance**2)) * mask, axis=1)
    effective = counts**2 / denominator
    return {"off_line_channels_per_ray_quantiles": np.quantile(counts, [0, .1, .5, .9, 1]).tolist(),
            "globally_off_line_channels": np.flatnonzero(mask.all(axis=0)).tolist(),
            "channel_coverage_counts": mask.sum(axis=0).tolist(), "off_line_pixel_channel_count": int(mask.sum()),
            "conditional_effective_channels_per_ray_quantiles": np.quantile(effective, [0, .1, .5, .9, 1]).tolist(),
            "effective_rank_all_channels": float(len(covariance)**2 / np.sum(covariance**2))}
