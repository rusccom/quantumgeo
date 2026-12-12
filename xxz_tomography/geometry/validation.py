import numpy as np
from scipy.sparse.linalg import eigsh, expm_multiply

from xxz_tomography.xxz import reduced_rho, xxz_sparse

from .arrival import unfold
from .entropy import entropy_terms
from .geometry_control import confirm_small_quartets
from .settings import cases
from .storage import load_case


def full_reference(size, delta, time):
    matrix = xxz_sparse(size, delta)
    v0 = np.random.default_rng(59).standard_normal(matrix.shape[0])
    values, vectors = eigsh(matrix, k=1, which="SA", v0=v0, tol=1e-13)
    state = vectors[:, 0]
    sources = [(((np.arange(len(state)) >> r) & 1) - 0.5) * state for r in range(size)]
    matrix.setdiag(matrix.diagonal() - values[0])
    generator = (-1j) * matrix
    trajectory = expm_multiply(generator, sources[0], start=0., stop=time[-1],
                               num=len(time), traceA=generator.diagonal().sum())
    response = 2 * np.imag(trajectory @ np.asarray(sources).T)
    entropy = [entropy_terms(np.linalg.eigvalsh(reduced_rho(state, size, r)))
               for r in range(1, size // 2 + 1)]
    return values[0], np.array([0.] + entropy), response


def small_control(delta):
    raw = load_case(12, delta)
    energy, entropy, response = full_reference(12, delta, raw["time"])
    return dict(energy=float(abs(energy - raw["energy"])),
                entropy=float(np.max(np.abs(entropy - raw["entropy"]))),
                response=float(np.max(np.abs(response - unfold(raw["point_chi"])))))


def iteration_controls():
    ground, krylov, conservation = [], [], []
    for model in cases():
        raw = load_case(*model)
        conservation.append(np.abs(unfold(raw["point_chi"]).sum(axis=1)).max())
        if model[1] != 0:
            ground.append(float(raw["ground_residual"]))
            krylov.append(float(raw["krylov_error"]))
    return dict(max_ground_residual=max(ground), max_krylov_difference=max(krylov),
                max_total_spin_response=float(max(conservation)))


def numerical_controls(tables):
    geometry, models = tables["geometry"], tables["models"]
    small = {str(delta): small_control(delta) for delta in (0., 0.5, 0.8)}
    checks = iteration_controls()
    chords = [row for row in geometry if row["metric"] == "chord"]
    chord_ok = all(row["quartet_violations"] == 0 and row["gram_positive"] == 2
                   and row["gram_negative"] == 0 for row in chords)
    if not chord_ok or max(max(row.values()) for row in small.values()) > 1e-9:
        raise ArithmeticError("Independent finite-ring or Euclidean control failed")
    if max(checks.values()) > 2e-8:
        raise ArithmeticError("Ground state, Krylov refinement or spin conservation failed")
    wave_error = max(abs(row["wave_velocity"] - np.sinc(1 / row["size"]))
                     for row in models if row["delta"] == 0)
    if wave_error > 1e-7:
        raise ArithmeticError("Free-ring mode disagrees with its exact finite-size velocity")
    return dict(full_space_12_sites_absolute_errors=small, chord_controls_pass=chord_ok,
                exact_free_wave_max_error=float(wave_error), quartet_counts_checked=confirm_small_quartets(tables),
                max_grid_decimation_ratio_change=max(row["step_ratio_change"] for row in models),
                max_grid_decimation_time_change=max(row["step_max_time_change"] for row in models),
                **checks)
