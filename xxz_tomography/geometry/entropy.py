import numpy as np


def entropy_terms(probabilities):
    positive = probabilities[probabilities > 0]
    return float(-positive @ np.log(positive))


def occupations(bits):
    return np.bitwise_count(np.arange(1 << bits, dtype=np.uint32))


def charge_spectrum(full_state, charges, block, count):
    left = np.flatnonzero(charges[0] == count)
    right = np.flatnonzero(charges[1] == charges[2] - count)
    amplitudes = full_state[(right[:, None] << block) | left]
    return np.linalg.eigvalsh(amplitudes.T @ amplitudes)


def spin_entropy(full_state, size, block):
    charges = occupations(block), occupations(size - block), size // 2
    values = np.concatenate([
        charge_spectrum(full_state, charges, block, count) for count in range(block + 1)
    ])
    if values.min() < -1e-11 or abs(values.sum() - 1) > 1e-10:
        raise ArithmeticError("Unphysical block density matrix")
    return entropy_terms(values)


def spin_entropies(sector):
    state = np.zeros(1 << sector.size)
    state[sector.states] = sector.ground
    return np.array([0.] + [spin_entropy(state, sector.size, block)
                            for block in range(1, sector.size // 2 + 1)])


def fermion_entropy(kernel, block):
    indices = np.arange(block)
    correlation = kernel[(indices[:, None] - indices) % len(kernel)]
    levels = np.linalg.eigvalsh(correlation)
    if levels.min() < -1e-11 or levels.max() > 1 + 1e-11:
        raise ArithmeticError("Unphysical fermion occupations")
    levels = np.clip(levels, 0., 1.)
    return entropy_terms(levels) + entropy_terms(1 - levels)
