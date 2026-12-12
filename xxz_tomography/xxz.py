"""XXZ ring: sparse Hamiltonian, ground state, reduced density matrix."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh


def xxz_sparse(L, delta):
    """H = sum (SxSx + SySy + delta SzSz) on a ring, S=1/2, bit i = spin i."""
    dim = 1 << L
    s = np.arange(dim, dtype=np.int64)
    diag = np.zeros(dim)
    rows, cols, vals = [], [], []
    for i in range(L):
        j = (i + 1) % L
        same = ((s >> i) & 1) == ((s >> j) & 1)
        diag += np.where(same, 0.25 * delta, -0.25 * delta)
        flip = s[~same] ^ ((1 << i) | (1 << j))
        rows.append(flip)
        cols.append(s[~same])
        vals.append(np.full(len(flip), 0.5))
    rows = np.concatenate(rows + [s])
    cols = np.concatenate(cols + [s])
    vals = np.concatenate(vals + [diag])
    return csr_matrix((vals, (rows, cols)), shape=(dim, dim))


def ground_state(L, delta):
    H = xxz_sparse(L, delta)
    w, v = eigsh(H, k=1, which="SA")
    state = v[:, 0]
    norm = np.linalg.norm(state)
    if not np.isfinite(w[0]) or not np.isfinite(norm) or norm == 0:
        raise FloatingPointError("eigensolver returned a non-finite ground state")
    return state / norm


def reduced_rho(psi, L, ell):
    """rho_A for sites 0..ell-1 (low bits)."""
    M = psi.reshape(1 << (L - ell), 1 << ell)
    return M.T @ M.conj()


def bond_ops_open(ell, delta):
    """Dense bond-energy operators h_i (i=0..ell-2) on the ell-site interval."""
    dim = 1 << ell
    s = np.arange(dim)
    ops = []
    for i in range(ell - 1):
        j = i + 1
        same = ((s >> i) & 1) == ((s >> j) & 1)
        h = np.zeros((dim, dim))
        h[s, s] = np.where(same, 0.25 * delta, -0.25 * delta)
        flip = s[~same] ^ ((1 << i) | (1 << j))
        h[flip, s[~same]] = 0.5
        ops.append(h)
    return ops
