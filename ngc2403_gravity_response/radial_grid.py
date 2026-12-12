"""Physical radial refinement joined to logarithmic inner and outer tails."""
import numpy as np


def validate_grid_parameters(bounds, interval, step_kpc, tail_count):
    if len(bounds) != 2 or len(interval) != 2:
        raise ValueError("Bounds and refinement interval must each contain two radii")
    if not np.all(np.isfinite([*bounds, *interval, step_kpc, tail_count])):
        raise ValueError("Grid parameters must be finite")
    if not 0 < bounds[0] <= interval[0] < interval[1] <= bounds[1]:
        raise ValueError("Use a positive ordered refinement interval within the radial bounds")
    if step_kpc <= 0 or tail_count < 2 or int(tail_count) != tail_count:
        raise ValueError("Use a positive physical step and an integer tail count of at least two")


def logarithmic_tail(inner, outer, maximum_log_step):
    cells = int(np.ceil(np.log(outer/inner)/maximum_log_step))
    return np.geomspace(inner, outer, cells+1)


def build_radial_grid(bounds, interval, step_kpc, tail_count=1801):
    """Keep the tail log step at most that of tail_count global geometric nodes."""
    validate_grid_parameters(bounds, interval, step_kpc, tail_count)
    maximum_log_step = np.log(bounds[1]/bounds[0])/(tail_count-1)
    inner = logarithmic_tail(bounds[0], interval[0], maximum_log_step)
    outer = logarithmic_tail(interval[1], bounds[1], maximum_log_step)
    cells = int(np.ceil((interval[1]-interval[0])/step_kpc))
    refined = np.linspace(interval[0], interval[1], cells+1)
    return np.r_[inner[:-1], refined, outer[1:]]
