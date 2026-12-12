"""Cross-check scaled propagation against the path expansion and unscaled gates."""

import math

import numpy as np

from ..dephasing.reference import dense
from . import paths
from .cascade import Cascade


def operations(d, n):
    leaves = 4**n
    internal = 8*d*(leaves-1)//3
    return 2*(d-1) + internal + leaves*d*(3*d+2) + (d-1)*(d-2+2*n)


def expense(m, q):
    d = 2**m
    rho = q**(-10) / 4
    n = math.ceil(2*(2*d+1)*math.log(q) / math.log(rho))
    count = operations(d, n)
    order = (m+2*n+1)*(d*4**n+1)
    log_radius = (2*m+5*n+2*d+1)*math.log10(q) - math.log10(2)
    log_eps = -(count+3)*math.log10(2) + 4*m*math.log10(q) + (order+1)*log_radius
    constant = 1 + .75*q**(-6)/(1-rho)
    weight = (q**2+q**4)**m
    log_mass = 2*order*log_eps + n*math.log10(16) + math.log10((2*constant+1)*weight)
    gain = (1-math.exp(-1))*9*weight/(16*(2*constant+1))
    return dict(m=m, d=d, n=n, q=q, base_operations=count, log10_epsilon=log_eps,
                log10_rounds_lower=-log_mass, gain_lower=gain)


def leading(row):
    m, n, q = (row[k] for k in ("m", "n", "q"))
    # epsilon=0 evaluates the leading coefficient after removing the wire powers.
    circuit = Cascade(m, n, q, 0.)
    circuit.dispatch()
    weights = np.array([q**(2*(m + j.bit_count())) for j in range(2**m)])
    measured = circuit.block() / 16**n
    expected = paths.moments(m, n, q) * np.outer(weights, weights)
    gap = float(np.max(abs(measured - expected)))
    if gap > 1e-10 or len(circuit.raw) != operations(2**m, n):
        raise ArithmeticError("Disagreement between gate sequence and noise histories")
    row.update(operations=len(circuit.raw), width=circuit.size, moment_error=gap)


def finite():
    circuit = Cascade(1, 1, .95, .1)
    circuit.dispatch()
    effect = dense(circuit.size, 0, circuit.raw, 1 - circuit.q)
    p = float(np.trace(effect[-2:, -2:]).real)
    block = effect[::-1, ::-1][:2, :2] / circuit.epsilon**(2*circuit.orders[-1])
    gap = float(np.max(abs(block - circuit.block())))
    if gap > 1e-10 or abs(effect.trace() - 1) > 1e-11:
        raise ArithmeticError("Scaled block does not match direct circuit")
    return dict(m=1, n=1, q=circuit.q, epsilon=circuit.epsilon, operations=len(circuit.raw), error=gap,
                mass=p, conditional_gain=float(block.sum().real / block.trace().real),
                full_gain=float(effect.sum().real))


def audit():
    result = paths.audit()
    for row in result["cases"]:
        leading(row)
    result["finite"] = finite()
    result["expense"] = expense(7, .99)
    result["scope"] = (
        "Дополнительная проверка конструкции после фиксации протокола поиска. Здесь m,n малы и "
        "не обязаны удовлетворять неравенству на хвост. Сравниваются ведущие коэффициенты при ε→0 "
        "и отдельно один малый пример при конечном ε. Отношение внутри последних d узлов само по "
        "себе не равно усилению всей схемы. Полное рекурсивное семейство не моделировалось. "
        "В expense для одного теоретического примера вычислены по формулам число операций "
        "базовой схемы и оценки B и log₁₀ k снизу при заданном в доказательстве ε. "
        "Для k использовано p≤(2K+1)ε^(2C₀)Q²Σ wⱼ. Числа округлены. Они характеризуют "
        "цену этого выбора параметров, без оценки минимальных затрат других реализаций."
    )
    return result
