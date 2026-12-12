"""Hold the half-filled ground state and nearest hopping fixed, vary third hopping."""

import numpy as np

from xxz_tomography.geometry.free_ring import momenta


def density_frequency(energy):
    # rho_q transfers one fermion by +2π/L. Only one occupied-to-empty pair survives.
    shifted = np.roll(energy, -1)
    pairs = (energy < 0) & (shifted > 0)
    if pairs.sum() != 1:
        raise ArithmeticError("Expected one transition across the Fermi edge")
    return float((shifted - energy)[pairs].item())


def frequency_control(size):
    k = momenta(size)
    first, third = np.cos(k), np.cos(k) + np.cos(3 * k) / 3
    if not np.array_equal(first < 0, third < 0):
        raise ArithmeticError("The half-filled Slater determinants differ")
    linear, cubic = density_frequency(first), density_frequency(third)
    step = np.sin(np.pi / size)
    reference = np.array([2 * step, (8 / 3) * step**3])
    relative = np.abs(np.array([linear, cubic]) / reference - 1)
    if not np.all(relative < 1e-8):
        raise ArithmeticError("Density transition frequency disagrees with the exact formula")
    return dict(size=size, same_projector=True, linear_frequency=linear, cubic_frequency=cubic,
                half_period_ratio=linear / cubic, max_relative_error=float(relative.max()))


def argument():
    return {
        "states": "Одночастичные моды обеих моделей при общей границе — плоские волны. "
                  "На этих сетках cos k ≠ 0 и cos k + cos(3k)/3 = 4 cos³ k / 3 имеет тот же знак. "
                  "При половинном заполнении заняты те же моды. Основные состояния совпадают "
                  "с точностью до общей фазы, поэтому совпадают все их энтропии.",
        "observable": "Для плотности при q=2π/L ровно один переход из занятой в пустую моду "
                      "соединяет k=−π/2±π/L. Разности энергий равны 2 sin(π/L) и (8/3) sin³(π/L).",
        "result": "Отношение полупериодов равно 3/(4 sin²(π/L)) и растёт как L². Одной сменой "
                  "единицы времени на всех размерах спектры не совместить.",
        "scope": "Две конечнодальние модели свободных фермионов. Во второй есть переходы через "
                 "три узла и нулевая производная дисперсии на уровне Ферми. Период моды не "
                 "измеряет предельную скорость фронта. Ограничение на линейную дисперсию здесь не принято.",
        "related": "https://arxiv.org/abs/2104.10913",
    }
