from pathlib import Path

import numpy as np

from xxz_tomography.tomography import v_bethe


RESULTS = Path(__file__).resolve().parent / "results"
FREE_SIZES = (12, 16, 20, 24, 32, 40, 64, 80, 120, 160)
SPIN_SIZES = (12, 16, 20, 24)
INTERACTIONS = (0.5, 0.8)
FRACTIONS = (0.10, 0.25, 0.50)
WINDOWS = (0.65, 0.75, 0.85)
PRIMARY = (0.25, 0.75)
TIME_STEP = 0.025


def cases():
    return [(size, 0.0) for size in FREE_SIZES] + [
        (size, delta) for size in SPIN_SIZES for delta in INTERACTIONS
    ]


def time_grid(size, delta):
    duration = max(WINDOWS) * size / v_bethe(delta)
    return TIME_STEP * np.arange(int(np.ceil(duration / TIME_STEP)) + 1)


def raw_path(size, delta):
    return RESULTS / "raw" / f"ring_{size}_delta_{delta:.1f}.npz"
