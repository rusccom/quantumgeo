"""Parameterized chain Hamiltonian H(J) and target ensembles."""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from pauli import chain_param_strings, dense_pauli, pauli_string_action  # noqa: E402


def build_scatter(n, strings):
    """Stack (rows, cols, phases) for parameterized H(J) = sum_p J_p * P_p."""
    d = 2 ** n
    R, C, PH = [], [], []
    for sites, paulis in strings:
        r, c, ph = pauli_string_action(sites, paulis, n)
        R.append(r)
        C.append(c)
        PH.append(ph)
    return (jnp.array(np.stack(R)), jnp.array(np.stack(C)),
            jnp.array(np.stack(PH)), d)


def make_H_fn(scatter):
    R, C, PH, d = scatter
    P = R.shape[0]

    def H_of_J(J):
        vals = (J[:, None] * PH).reshape(-1)
        H = jnp.zeros((d, d), dtype=jnp.complex128)
        H = H.at[R.reshape(-1), C.reshape(-1)].add(vals)
        return H
    return H_of_J, P, d


def gue_matrix(d, rng):
    A = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    G = (A + A.conj().T) / 2
    G = G - np.trace(G) / d * np.eye(d)
    ev = np.linalg.eigvalsh(G)
    norm = np.linalg.norm(ev)
    if not np.isfinite(norm) or norm == 0:
        raise FloatingPointError("GUE normalization is non-finite or zero")
    return G / norm


def gue_spectrum(d, rng):
    return np.linalg.eigvalsh(gue_matrix(d, rng))


def random_chain_H(n, rng):
    """Random NN-chain H, spectrum-normalized. Returns (H, J_normalized)."""
    strings = chain_param_strings(n)
    J = rng.standard_normal(len(strings))
    d = 2 ** n
    H = np.zeros((d, d), dtype=np.complex128)
    for (s, p), j in zip(strings, J):
        H += j * dense_pauli(s, p, n)
    nrm = np.linalg.norm(np.linalg.eigvalsh(H))
    if not np.isfinite(nrm) or nrm == 0:
        raise FloatingPointError("chain normalization is non-finite or zero")
    return H / nrm, J / nrm
