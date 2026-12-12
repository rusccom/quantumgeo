"""Pauli string machinery (permutation+phase, memory-light)."""
import numpy as np


def pauli_string_action(sites, paulis, n):
    """Pauli string acting on n qubits. Returns (rows, cols, phases): H[rows[b], b] += phase[b].
    sites: list of qubit indices; paulis: list in {1,2,3}=X,Y,Z. Bit i of basis index = qubit i."""
    d = 2 ** n
    b = np.arange(d)
    rows = b.copy()
    phases = np.ones(d, dtype=np.complex128)
    for s, p in zip(sites, paulis):
        bit = (rows >> s) & 1
        if p == 1:   # X
            rows = rows ^ (1 << s)
        elif p == 2:  # Y: |0>->i|1>, |1>->-i|0>
            phases = phases * (1j * (1 - 2 * bit))
            rows = rows ^ (1 << s)
        elif p == 3:  # Z
            phases = phases * (1 - 2 * bit)
    return rows, b, phases


def dense_pauli(sites, paulis, n):
    r, c, ph = pauli_string_action(sites, paulis, n)
    d = 2 ** n
    M = np.zeros((d, d), dtype=np.complex128)
    M[r, c] = ph
    return M


def chain_param_strings(n):
    """All allowed chain-local Pauli strings: weight-1 anywhere, weight-2 on (i,i+1)."""
    out = []
    for i in range(n):
        for a in (1, 2, 3):
            out.append(((i,), (a,)))
    for i in range(n - 1):
        for a in (1, 2, 3):
            for bb in (1, 2, 3):
                out.append(((i, i + 1), (a, bb)))
    return out  # length 12n-9
