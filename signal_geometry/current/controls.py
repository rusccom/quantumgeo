"""Check the operator sign and both fermion boundary conditions in full spin space."""

import numpy as np

from ..acquisition import exchanges
from .physics import observe
from .spin_reference import reference


def error(a, b):
    return float(np.max(abs(a - b)))


def compare(size):
    couplings = exchanges(size, 1, .6)
    time = np.linspace(0, size, size * 20 + 1)
    sites = np.arange(size)
    exact = reference(couplings, time)
    actual = observe(couplings, time, sites)
    mirrored = observe(couplings[::-1], time, -sites)
    scale = 1.75
    faster = observe(scale * couplings, time / scale, sites)
    checks = dict(actual["errors"])
    for key, parity, power in (("current", -1, 2), ("energy", 1, 1)):
        checks[f"spin_{key}"] = error(actual[key], exact[key])
        checks[f"reflection_{key}"] = error(actual[key], parity * mirrored[key])
        checks[f"scale_{key}"] = error(actual[key] * scale**power, faster[key])
    if not all(np.isfinite(v) and v < 1e-9 for v in checks.values()):
        raise ArithmeticError(f"Local observable discrepancy at L={size}: {checks}")
    return dict(size=size, errors=checks)
