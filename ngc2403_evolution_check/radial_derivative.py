"""Diagonal-norm SBP(4,2) first derivative on a uniform radial grid."""
import numpy as np

BOUNDARY_NUMERATOR = np.array([[-48, 59, -8, -3, 0, 0], [-1, 0, 1, 0, 0, 0],
                               [8, -59, 0, 59, -8, 0], [3, 0, -59, 0, 64, -8]])
BOUNDARY_DENOMINATOR = np.array([34, 2, 86, 98])
NORM_NUMERATOR = np.array([17, 59, 43, 49])
REFERENCE = "https://ntrs.nasa.gov/api/citations/20140004064/downloads/20140004064.pdf#page=34"


def grid_spacing(radius):
    radius = np.asarray(radius, dtype=float)
    if radius.ndim != 1 or len(radius) < 9 or not np.all(np.isfinite(radius)):
        raise ValueError("SBP(4,2) requires at least nine finite radial nodes")
    step = radius[1]-radius[0]
    if step <= 0 or not np.allclose(np.diff(radius), step, rtol=1e-10, atol=1e-13):
        raise ValueError("SBP(4,2) requires a uniform increasing radial grid")
    return step


def norm_weights(radius):
    step = grid_spacing(radius)
    weight = np.ones(len(radius))
    weight[:4], weight[-4:] = NORM_NUMERATOR/48, NORM_NUMERATOR[::-1]/48
    return step*weight


def derivative_matrix(radius):
    step, count = grid_spacing(radius), len(radius)
    matrix = (np.eye(count, k=-2)-8*np.eye(count, k=-1)
              +8*np.eye(count, k=1)-np.eye(count, k=2))/12
    matrix[:4] = 0
    matrix[:4, :6] = BOUNDARY_NUMERATOR/BOUNDARY_DENOMINATOR[:, None]
    matrix[-4:] = -matrix[:4][::-1, ::-1]
    return matrix/step
