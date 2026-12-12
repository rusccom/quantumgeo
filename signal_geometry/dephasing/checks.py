"""Small independent calculations and two exact schedule formulas."""

import numpy as np

from ..active.response import coefficient, propagation
from ..robustness.channel import occupation
from . import circuits, entropy, propagate, reference


def uniform_tree(width, q):
    # Supports are on left and right branches of the final merging gate.
    split = width // 2
    distance = np.maximum(1, np.minimum(np.arange(width), np.arange(width)[::-1]))
    depth = split - distance
    cost = abs(depth[:, None] - depth)
    cost[:split, split:] = depth[:split, None] + depth[None, split:]
    cost[split:, :split] = cost[:split, split:].T
    return q**cost / width


def split_mass(width, q):
    half = (1 + q) / 2
    return 2 + sum(2**(k - 1) * q**(2**k - 1) * half**(2 * (k - 2))
                   for k in range(2, width.bit_length()))


def formula(name, matrix, error):
    width = len(matrix)
    if name == "tree":
        return float(np.max(abs(matrix - uniform_tree(width, 1 - error))))
    if name == "split":
        expected = split_mass(width, 1 - error)
        return float(max(abs(np.sum(matrix) - expected), abs(np.sum(abs(matrix)) - expected)))
    return None


def spin_gap(name, error):
    layers = circuits.program(name, 4)
    matrix = propagate.evolve(4, 2, layers, error)
    waves = [u[1:5] for u in propagation(12, 1.96)]
    predicted = occupation(waves, matrix, coefficient(np.pi / 2))
    return abs(predicted - reference.spin(4, 2, layers, error))


def small():
    dense, spin = [], []
    for name in circuits.PLAN["schedules"]:
        for error in circuits.PLAN["noise"]:
            spin.append(spin_gap(name, error))
            for width in (4, 8, 16):
                layers = circuits.program(name, width)
                actual = propagate.evolve(width, width // 2, layers, error)
                expected = reference.dense(width, width // 2, layers, error)
                dense.append(float(np.max(abs(actual - expected))))
    if max(dense + spin) > 1e-10:
        raise ArithmeticError("Disagreement with the explicit receiver")
    return dict(dense_cases=len(dense), dense_max_error=max(dense), spin_cases=len(spin),
                spin_max_error=max(spin), local_entropy=entropy.audit(circuits.PLAN["seed"]))


def split_argument():
    return [
        "В split каждый поворот на границе половин делит один ненулевой выход поровну, затем "
        "переносы проходят по пустым узлам. В отсутствие шума амплитуды листьев равны 1/√b. "
        "Дефазировка до разделения двух путей не меняет общее заполнение. После разделения каждая "
        "затронутая ветвь даёт множитель q. Дальнейшие переносы и разделения затрагивают только её.",
        "Для двух разных листьев наименьший общий двоичный интервал имеет размер n=2^k. "
        "При k=1 коэффициент равен 1/b. При k≥2 каждое следующее уменьшение размера с 2^s до "
        "2^(s−1), начиная с s=k и до s=2, добавляет на левой ветви 2^(s−2)−1 переносов "
        "и один поворот, на правой на один перенос больше. В самом первом разделении ветви разные.",
        "Суммарный показатель q равен n−1 плюс число выборов правой половины в остальных "
        "2(k−2) независимых развилках для равномерно выбранной упорядоченной пары этих листьев. "
        "Таких пар bn/2. Поэтому S=H=2+Σ_{k=2}^{log₂ b} 2^(k−1) q^(2^k−1) ((1+q)/2)^(2(k−2)). "
        "При любом q<1 ряд сходится. Для q=1 получаем b. Все оценки относятся к данной программе.",
    ]
