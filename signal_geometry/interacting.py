"""Time-domain XXZ probes on a fixed grid independent of any velocity model."""

import numpy as np

from xxz_tomography.geometry.arrival import bond_response, unfold
from xxz_tomography.geometry.entropy import spin_entropies
from xxz_tomography.geometry.response import evaluate, lanczos, spin_sources
from xxz_tomography.geometry.spin_sector import solve_sector
from xxz_tomography.geometry.validation import full_reference


def _peak(values):
    return float(np.max(np.abs(values)))


def _diagnostics(sector, point, coarse):
    errors = {
        "ground_residual": float(sector.residual),
        "norm_error": float(abs(sector.ground @ sector.ground - 1)),
        "total_spin_error": _peak(unfold(point).sum(axis=1)),
        "krylov_error": _peak(point - coarse),
        "bond_krylov_error": _peak(bond_response(point) - bond_response(coarse)),
    }
    if not all(error <= 2e-8 for error in errors.values()):
        raise ArithmeticError(f"Unresolved XXZ response for L={sector.size}: {errors}")
    return errors


def _measure(sector):
    # 22 L time steps of 1/40 reach 0.55 L including the endpoint.
    time = np.arange(22 * sector.size + 1) * 0.025
    entropy = spin_entropies(sector)
    steps = 6 * sector.size + 8
    chain = lanczos(sector, spin_sources(sector), steps)
    point = evaluate(chain, time, steps)
    coarse = evaluate(chain, time, steps - 24)
    if not np.isfinite(entropy).all():
        raise ArithmeticError("Non-finite ground-state entropy")
    return {
        "time": time,
        "point": point,
        "bond": bond_response(point),
        "entropy": entropy,
        "diagnostics": _diagnostics(sector, point, coarse),
    }


def sample(size, delta):
    """Return retarded site and two-site averaged Sz responses, indexed by time and radius."""
    if size < 4 or size % 2:
        raise ValueError("The half-filled sector requires an even ring with at least four sites")
    return _measure(solve_sector(size, delta))


def _control(size, delta):
    sector = solve_sector(size, delta)
    measured = _measure(sector)
    energy, entropy, point = full_reference(size, delta, measured["time"])
    # Average source and receiver separately on the full ring, without mirror reconstruction.
    pair_source = (point + np.roll(point, 1, axis=1)) / 2
    bond = (pair_source + np.roll(pair_source, -1, axis=1)) / 2
    errors = {
        "energy_error": float(abs(energy - sector.energy)),
        "entropy_error": _peak(entropy - measured["entropy"]),
        "point_error": _peak(point - unfold(measured["point"])),
        "bond_error": _peak(bond - unfold(measured["bond"])),
        **measured["diagnostics"],
    }
    if not all(error <= 1e-9 for error in errors.values()):
        raise ArithmeticError(f"Full-space check failed at L={size}, Δ={delta}: {errors}")
    return {"size": size, "delta": delta, **errors}


def controls():
    return [_control(size, delta) for size in (10, 12) for delta in (0.5, 0.8)]
