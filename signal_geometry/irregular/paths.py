"""Independent noise labels for binary dispatch followed by quaternary routing."""

import numpy as np


def _tags(slot, leaf, gap):
    word = slot + leaf
    for level, branch in enumerate(word):
        prefix = word[:level]
        for contact in range(branch + 1):
            yield ("send", prefix, contact)
        if level >= len(slot):
            yield ("receive-source", prefix, branch)
            for later in range(branch + 1, 4):
                yield ("receive-target", prefix, later)
    for step in range(gap + 1):
        yield ("cross", word, step)


def _paths(m, n, j):
    slot = tuple(map(int, format(j, f"0{m}b")))
    gap = 2 * (1 << m) - j
    expected = m + j.bit_count() + 5 * n + gap + 1
    labels = []
    for k in range(4**n):
        leaf = tuple((k >> (2 * level)) & 3 for level in reversed(range(n)))
        tags = tuple(_tags(slot, leaf, gap))
        if len(tags) != expected or len(set(tags)) != expected:
            raise ArithmeticError("Incorrect path length or repeated noise label")
        labels.append(frozenset(tags))
    return labels


def _overlap(first, second, m, n):
    i, a = first
    j, b = second
    if i != j:
        width = (i ^ j).bit_length()
        return m - width + (i >> width).bit_count() + 1
    if a != b:
        trailing = ((a ^ b).bit_length() - 1) // 2
        shared = n - trailing - 1
        divergence = abs(((a >> (2 * trailing)) & 3) - ((b >> (2 * trailing)) & 3))
        return m + i.bit_count() + 5 * shared + 4 - divergence
    return m + i.bit_count() + 5 * n + 2 * (1 << m) - i + 1


def _entry(settings, paths, i, j):
    m, n, q = settings
    histogram = {}
    for a, first in enumerate(paths[i]):
        for b, second in enumerate(paths[j]):
            common = _overlap((i, a), (j, b), m, n)
            if len(first & second) != common:
                raise ArithmeticError("Noise overlap disagrees with the common prefix")
            # Every repeated sign cancels, even when path lengths differ.
            exponent = len(first ^ second) - len(first) - len(second)
            histogram[exponent] = histogram.get(exponent, 0) + 1
    return sum(count * q**exponent for exponent, count in histogram.items()) / 16**n


def moments(m, n, q):
    """Return E[A Aᵀ] in emission order j=0,…,2^m−1, with each E[Aⱼ]=1."""
    if m < 1 or n < 1 or not 0 < q <= 1:
        raise ValueError("Invalid routing parameters")
    slots = range(1 << m)
    paths = [_paths(m, n, j) for j in slots]
    return np.array([[_entry((m, n, q), paths, i, j) for j in slots] for i in slots])


def _check(m, n, q):
    matrix = moments(m, n, q)
    ratio = q**(-10) / 4
    split = (6 * q**(-6) + 4 * q**(-4) + 2 * q**(-2)) / 16
    prefix_sum = split * sum(ratio**k for k in range(n))
    tail = ratio**n * q**(-2 * (2 * (1 << m) + 1))
    bound = q**(-4 * m) * (prefix_sum + tail)
    direct = [q**(-2 * (m + j.bit_count())) * (prefix_sum + tail * q**(2 * j)) for j in range(1 << m)]
    error = float(np.max(abs(matrix.diagonal() - direct)))
    covariance = matrix - 1
    if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(covariance)[0] < -1e-10:
        raise ArithmeticError("Invalid covariance of normalized amplitudes")
    if error > 1e-10 * bound or matrix.max() > bound + 1e-10 or matrix.min() < 1 - 1e-10:
        raise ArithmeticError("Inconsistent normalized second moments")
    weights = np.array([q**(2*(m + j.bit_count())) for j in range(1 << m)])
    block = matrix * np.outer(weights, weights)
    count = 2**m * 4**n
    return dict(m=m, n=n, q=q, paths=count, ordered_pairs=count**2,
                diagonal_error=error, max_second_moment=float(matrix.max()), upper_bound=bound,
                tail=tail, conditional_gain=float(block.sum() / block.trace()))


def audit():
    cases = [(2, 3, .99), (1, 3, .9), (2, 2, .95), (3, 2, .99), (2, 1, .95)]
    rows = [_check(*settings) for settings in cases]
    return dict(order="j=0,…,2^m−1", cases=rows, checked_pairs=sum(row["ordered_pairs"] for row in rows))
