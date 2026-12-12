"""Half-filled XX ring. Propagate both source sites without translation symmetry."""

import numpy as np

from xxz_tomography.geometry.arrival import bond_response, unfold
from xxz_tomography.geometry.free_ring import free_ring, momenta

from .spin_control import full_spin


def _vector(values):
    vector = np.asarray(values)
    if vector.ndim != 1 or not vector.size or np.iscomplexobj(vector):
        raise ValueError("Expected a nonempty real vector")
    vector = np.asarray(vector, dtype=float)
    if not np.all(np.isfinite(vector)):
        raise ValueError("Nonfinite ring input")
    return vector


def _signed_bonds(couplings):
    bonds = _vector(couplings).copy()
    if len(bonds) < 4 or len(bonds) % 2 or np.any(bonds <= 0):
        raise ValueError("Expected a positive coupling on every bond of an even ring")
    # Jordan-Wigner winding sign (-1)^(N-1) in the sector N=L/2.
    if (len(bonds) // 2) % 2 == 0:
        bonds[-1] *= -1
    return bonds


def _uniform_comparison(matrix, projector):
    size = len(matrix)
    k = momenta(size)
    occupied = np.exp(1j * np.outer(np.arange(size), k[np.cos(k) < 0]))
    uniform = (occupied @ occupied.conj().T).real / size
    distance = np.linalg.norm(projector - uniform, ord="fro")
    commutator = np.linalg.norm(matrix @ uniform - uniform @ matrix, ord="fro")
    return dict(projector_distance_to_uniform=float(distance), commutator_with_uniform=float(commutator))


def _diagonalize(bonds):
    sites = np.arange(len(bonds))
    hopping = np.zeros((len(bonds), len(bonds)))
    hopping[sites, (sites + 1) % len(bonds)] = bonds / 2
    matrix = hopping + hopping.T
    energy, modes = np.linalg.eigh(matrix)
    count = len(bonds) // 2
    gap = energy[count] - energy[count - 1]
    if gap <= np.finfo(float).eps * len(bonds) * np.max(abs(energy)):
        raise ArithmeticError("Unresolved gap at half filling")
    projector = modes[:, :count] @ modes[:, :count].T
    defect = max(np.max(abs(projector @ projector - projector)), np.max(abs(projector - projector.T)))
    # A pi turn at zero reverses the expectation of the two incident bonds.
    excess = -2 * (bonds[0] * projector[0, 1] + bonds[-1] * projector[0, -1])
    diagnostics = dict(gap=float(gap), projector_error=float(defect), excess_energy=float(excess),
                       ground_energy=float(energy[:count].sum()))
    diagnostics.update(_uniform_comparison(matrix, projector))
    return energy, modes, projector[0, 0], diagnostics


def _propagate(phases, modes, source):
    count = len(modes) // 2
    weights = modes[source, :, None] * modes.T
    filled = phases[:, :count] @ weights[:count]
    empty = phases[:, count:] @ weights[count:]
    return filled, empty


def _energy_density(u, v, occupancy, bonds):
    # u=U|0>, v=UP|0>. Only the cyclic first off-diagonal of delta P enters.
    change = (4 * occupancy * u - 2 * v) * np.roll(u, -1, axis=1).conj()
    change -= 2 * u * np.roll(v, -1, axis=1).conj()
    excess = change.real * bonds
    return (excess + np.roll(excess, 1, axis=1)) / 2


def _block(phases, modes, occupancy, bonds):
    filled, empty = _propagate(phases, modes, 0)
    point = 2 * (filled.conj() * empty).imag
    energy = _energy_density(filled + empty, filled, occupancy, bonds)
    filled, empty = _propagate(phases, modes, 1)
    both_sources = point + 2 * (filled.conj() * empty).imag
    bond = (both_sources + np.roll(both_sources, -1, axis=1)) / 4
    return point, bond, energy


def _check(signals, diagnostics):
    spin = max(np.max(abs(signals[key].sum(axis=1))) for key in ("point", "bond"))
    energy = np.max(abs(signals["energy"].sum(axis=1) - diagnostics["excess_energy"]))
    diagnostics.update(spin_error=float(spin), energy_error=float(energy))
    if not np.all(np.isfinite(list(diagnostics.values()))):
        raise ArithmeticError("Nonfinite XX response")
    if max(spin, diagnostics["projector_error"], energy / abs(diagnostics["ground_energy"])) > 1e-9:
        raise ArithmeticError("Half-filled projector or conserved quantity failed")


def traces(couplings, time):
    """Return retarded point/bond signals and excess site energies, each shaped (time, site)."""
    bonds, times = _signed_bonds(couplings), _vector(time)
    if np.any(times < 0):
        raise ValueError("Retarded responses require nonnegative observation times")
    energy, modes, occupancy, diagnostics = _diagonalize(bonds)
    signals = {key: np.empty((len(times), len(bonds))) for key in ("point", "bond", "energy")}
    for start in range(0, len(times), 512):
        section = slice(start, start + 512)
        phases = np.exp(-1j * np.outer(times[section], energy))
        arrays = _block(phases, modes, occupancy, bonds)
        signals["point"][section], signals["bond"][section], signals["energy"][section] = arrays
    _check(signals, diagnostics)
    return dict(signals, diagnostics=diagnostics)


def _control(size):
    time = np.linspace(0, size, size * 20 + 1)
    couplings = 1 + 0.6 * np.sin(2 * np.pi * (np.arange(size) + 0.5) / size)
    ref = full_spin(couplings, time)
    actual = traces(couplings, time)
    errors = {key: float(np.max(abs(actual[key] - ref[key]))) for key in ("point", "bond", "energy")}
    errors["ground_energy"] = abs(actual["diagnostics"]["ground_energy"] - ref["ground_energy"])
    uniform = traces(np.ones(size), time)
    point = free_ring(size, time)["point_chi"]
    errors["uniform_point"] = float(np.max(abs(uniform["point"] - unfold(point))))
    errors["uniform_bond"] = float(np.max(abs(uniform["bond"] - unfold(bond_response(point)))))
    if not np.all(np.isfinite(list(errors.values()))) or max(errors.values()) > 1e-9:
        raise ArithmeticError(f"Finite spin or uniform ring control failed at L={size}: {errors}")
    return dict(size=size, max_absolute_errors=errors, diagnostics=actual["diagnostics"])


def controls():
    """Compare both parity sectors with full spin time evolution and the uniform Fourier solver."""
    return [_control(size) for size in (10, 12)]
