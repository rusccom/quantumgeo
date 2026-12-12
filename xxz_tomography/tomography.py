"""Entanglement-Hamiltonian tomography for interacting XXZ:
fit K_A = -ln(rho_A) by sum_i beta_i * h_i + const; compare beta-profile to the
CFT chord and extract velocity.  Residuals are measured modulo additive c I.
Bethe ansatz: v = pi*sqrt(1-D^2)/(2*arccos D)."""
import numpy as np

from xxz_tomography.xxz import bond_ops_open, ground_state, reduced_rho


def modular_full(rho, floor=1e-13):
    if not 0 < floor < 1:
        raise ValueError("eigenvalue floor must lie between zero and one")
    w, V = np.linalg.eigh(rho)
    if not np.all(np.isfinite(w)):
        raise FloatingPointError("density-matrix eigenvalues are non-finite")
    w = np.clip(w, floor, None)
    return -(V * np.log(w)) @ V.conj().T


def chord_weight(x, ell, L):
    return 2 * np.pi * chord_length(x, L) * chord_length(ell - x, L) \
        / chord_length(ell, L)


def chord_length(x, L):
    return (L / np.pi) * np.sin(np.pi * x / L)


def remove_constant(matrix):
    """Project an operator to the quotient by physically irrelevant c I."""
    dim = matrix.shape[0]
    return matrix - np.trace(matrix) * np.eye(dim) / dim


def fit_profile(K, ops):
    centered_K = remove_constant(K)
    basis = [remove_constant(op) for op in ops]
    design = np.stack([op.ravel() for op in basis], axis=1)
    beta, _, rank, _ = np.linalg.lstsq(design, centered_K.ravel(), rcond=None)
    if rank != design.shape[1] or not np.all(np.isfinite(beta)):
        raise np.linalg.LinAlgError("modular-profile fit is rank-deficient or non-finite")
    centered_fit = (design @ beta).reshape(K.shape)
    norm = np.linalg.norm(centered_K)
    if not np.isfinite(norm) or norm == 0:
        raise FloatingPointError("centered modular Hamiltonian has invalid norm")
    resid = np.linalg.norm(centered_K - centered_fit) / norm
    return beta, resid


def v_bethe(delta):
    if not np.isfinite(delta) or not -1 < delta < 1:
        raise ValueError("Bethe velocity formula requires -1 < delta < 1")
    return np.pi * np.sqrt(1 - delta ** 2) / (2 * np.arccos(delta))


def interval_velocity(rho, L, ell, delta, floor=1e-13):
    K = modular_full(rho, floor)
    beta, resid = fit_profile(K, bond_ops_open(ell, delta))
    x = np.arange(1, ell)
    w = chord_weight(x, ell, L)
    vinv = float(np.sum(w * beta) / np.sum(w * w))
    if not np.isfinite(vinv) or vinv == 0:
        raise FloatingPointError("fitted inverse velocity is non-finite or zero")
    return 1 / vinv, beta, resid, w


def run(L, ell, delta):
    psi = ground_state(L, delta)
    v, beta, resid, w = interval_velocity(reduced_rho(psi, L, ell), L, ell, delta)
    print(f"L={L} l={ell} Delta={delta}:  centered residual={resid:.4f}  "
          f"v_measured={v:.4f}  v_Bethe={v_bethe(delta):.4f}  "
          f"ratio={v / v_bethe(delta):.4f}")
    prof = "  ".join(f"{b:6.3f}" for b in beta)
    ref = "  ".join(f"{w_ / v_bethe(delta):6.3f}" for w_ in w)
    print(f"   beta_i:    {prof}\n   CFT/v_B:   {ref}")


if __name__ == "__main__":
    for delta in (0.0, 0.5, 0.8):
        run(20, 6, delta)
