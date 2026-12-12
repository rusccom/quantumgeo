"""An all-size certificate. Every inequality is checked in exact rational arithmetic."""

from fractions import Fraction
from math import factorial

LO = Fraction("2.40482555") / 2
HI = Fraction("2.40482556") / 2
A, B = Fraction("0.77"), Fraction("0.64")


def partial(order, lo, hi, last, lower):
    total = Fraction()
    for k in range(last + 1):
        x = lo if (k % 2 == 0) == lower else hi
        total += (-1)**k * x**(2 * k + order) / (factorial(k) * factorial(k + order))
    return total


def certify_root():
    left = partial(0, LO, LO, 11, True)
    right = partial(0, HI, HI, 12, False)
    if not left > 0 > right or HI**2 >= 2:
        raise ArithmeticError("Uncertified first zero of J0")


def weights():
    low = [partial(n, LO, HI, 11, True) for n in (1, 2)]
    high = [partial(n, LO, HI, 12, False) for n in (1, 2)]
    square = sum(x**2 for x in low)
    if not all(0 < x <= y for x, y in zip(low, high, strict=True)):
        raise ArithmeticError("Invalid Bessel enclosure")
    if not high[0]**2 < A**2 * square or not high[1]**2 < B**2 * square:
        raise ArithmeticError("Uncertified rotation weights")
    if sum(x**2 for x in high) >= 1:
        raise ArithmeticError("The truncated packet norm bound failed")
    return square


def tail(start):
    return HI**start / factorial(start) / (1 - HI / (start + 1))


def certificate():
    certify_root()
    norm2 = weights()
    overlap = A * (HI**5 / factorial(5) + tail(7)) + B * (HI**4 / factorial(4) + tail(8))
    if 4 * tail(10) >= norm2:
        raise ArithmeticError("The direct packet is below the tail bound")
    lower = Fraction(1, 2) + norm2 - 4 * tail(10) - overlap**2
    if lower <= Fraction(95, 100):
        raise ArithmeticError("Uniform single-copy target not certified")
    return dict(min_size=12, lower_rounded_down=(lower * 10**8 // 1) / 10**8,
                root_bracket=[float(2 * LO), float(2 * HI)], squared_norm_lower=float(norm2),
                overlap_upper=float(overlap), direct_loss_upper=float(4 * tail(10)),
                comparison="Проверено целочисленной арифметикой до округления чисел для отчёта.")
