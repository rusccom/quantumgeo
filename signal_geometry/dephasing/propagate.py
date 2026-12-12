"""Apply a layer in linear work per pair and check the resulting effect."""

import numpy as np


def rotate(matrix, left, rotations):
    if len(left) == 1:
        part = matrix[left[0]:left[0] + 2]
        part[:] = rotations[0].T @ part
        return
    if left[-1] - left[0] == 2 * len(left) - 2:
        block = matrix[left[0]:left[-1] + 2].reshape(len(left), 2, -1)
        block[:] = rotations.transpose(0, 2, 1) @ block
        return
    positions = left[:, None] + np.arange(2)
    matrix[positions] = rotations.transpose(0, 2, 1) @ matrix[positions]


def evolve(width, output, layers, error):
    matrix = np.zeros((width, width))
    matrix[output, output] = 1
    q = 1 - error
    for left, rotations in layers:
        indices = (left[:, None] + np.arange(2)).ravel()
        active = slice(indices[0], indices[-1] + 1) if indices[-1] - indices[0] + 1 == len(indices) else indices
        saved = matrix[indices, indices]
        matrix[active] *= q
        matrix[:, active] *= q
        matrix[indices, indices] = saved
        rotate(matrix, left, rotations)
        rotate(matrix.T, left, rotations)
    return matrix


def inspect(matrix):
    gap = float(np.max(abs(matrix - matrix.T)))
    trace = float(np.trace(matrix))
    smallest = float(np.linalg.eigvalsh(matrix)[0])
    if max(gap, abs(trace - 1), -smallest) > 1e-9:
        raise ArithmeticError("Invalid one-body effect")
    return dict(mass=float(np.sum(abs(matrix))), gain=float(matrix.sum()),
                purity=float(np.sum(matrix**2)), trace=trace, smallest=smallest, skew=gap)
