"""Full beam quadrature with positive LOS mixtures and converged velocity deposition."""
from functools import lru_cache
import numpy as np
from scipy.special import ndtr

from ngc2403_forward_check.spectra import channel_edges, extract_models
from ngc2403_vertical_check.geometry import centers, layer_geometry


def velocity_grid(step):
    return np.arange(-400., 700. + step / 2, step)


@lru_cache(maxsize=32)
def channel_kernel(axis, width, step):
    lower, upper = channel_edges(np.asarray(axis))
    grid = velocity_grid(step)[:, None]
    return (ndtr((upper - grid) / width) - ndtr((lower - grid) / width)) / (upper - lower)


def deposit(values, weight, step):
    grid = velocity_grid(step)
    position = (values.reshape(len(values), -1) - grid[0]) / step
    index = np.floor(position).astype(int)
    if np.any(index < 0) or np.any(index >= len(grid) - 1):
        raise ValueError("A LOS velocity leaves the deposition grid")
    fraction = position - index
    offset = np.arange(len(values))[:, None] * len(grid)
    lower = np.bincount((index + offset).ravel(), (weight.reshape(position.shape) * (1 - fraction)).ravel(), minlength=len(values) * len(grid))
    upper = np.bincount((index + offset + 1).ravel(), (weight.reshape(position.shape) * fraction).ravel(), minlength=len(values) * len(grid))
    return (lower + upper).reshape(len(values), len(grid))


def layer_profile(context, stamps, curve, scenario, options):
    halo = options["halo"]
    prefix = "halo" if halo else "thin"
    layer = layer_geometry(context, stamps, scenario[prefix + "_fwhm_kpc"], options["order"])
    velocity = centers(layer, curve, scenario, halo)
    histogram = deposit(velocity, layer["weight"], options["step"])
    kernel = channel_kernel(tuple(context["axis"]), scenario[prefix + "_sigma_kms"], options["step"])
    return histogram @ kernel


def profile_block(context, stamps, curve, scenario, options):
    thin = layer_profile(context, stamps, curve, scenario, options | {"halo": False})
    fraction = scenario["halo_fraction"]
    if fraction == 0:
        return thin
    halo = layer_profile(context, stamps, curve, scenario, options | {"halo": True})
    return (1 - fraction) * thin + fraction * halo


def evaluate(context, stamps, curve, scenario, options):
    blocks = []
    for start in range(0, len(context["indices"]), 8):
        portion = {key: value[start:start + 8] for key, value in stamps.items()}
        blocks.append(profile_block(context, portion, curve, scenario, options))
    profiles = np.concatenate(blocks)
    profiles *= context["amplitude"][:, None] / profiles.max(axis=1)[:, None]
    return extract_models(context, profiles) | {"profiles": profiles}
