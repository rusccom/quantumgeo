"""Dimension dependence from the skew information of the one-particle effect."""

import math

import numpy as np


def potential(matrix, labels):
    eigen, vectors = np.linalg.eigh(matrix)
    if eigen[0] < -1e-10:
        raise ArithmeticError("Negative effect")
    positive = eigen[eigen > 0]
    entropy = -float(positive @ np.log(positive))
    root = (vectors * np.sqrt(np.maximum(0., eigen))) @ vectors.conj().T
    gap = labels[:, None] - labels
    moment = float(np.sum(abs(gap * root)**2))
    return entropy, moment


def labels(width, layers):
    position = np.arange(width, dtype=float)
    for left, _ in layers:
        position[left] = position[left + 1] = left + .5
    return position


def bound(matrix, layers, error):
    entropy, moment = potential(matrix, labels(len(matrix), layers))
    radius = math.sqrt(1 + moment)
    capacity = (3 + math.pi * radius) * (1 + moment / radius**2)
    if error**2 * moment > (1 - error) * entropy + 1e-7:
        raise ArithmeticError("Moment exceeds entropy bound")
    if np.sum(abs(matrix)) > capacity + 1e-8:
        raise ArithmeticError("Incorrect conversion of the moment")
    return dict(entropy=entropy, moment=moment, moment_bound=capacity)


def change(matrix, position, index, error):
    info, moment = potential(matrix, position)
    shift = index + .5 - position[index]
    position[index] += shift
    matrix[index, :index] *= 1 - error
    matrix[index, index + 1:] *= 1 - error
    matrix[:, index] = matrix[index].conj()
    after, value = potential(matrix, position)
    return error**2 * (value - moment) - (1 - error) * shift**2 * (after - info)


def audit(seed):
    rng = np.random.default_rng(seed)
    scores = []
    for width in (2, 5, 12, 17):
        for rank in (1, width // 2, width):
            for error in (0., .001, .01, .1, .6, 1.):
                raw = rng.standard_normal((2, width, rank))
                x = raw[0] + 1j * raw[1]
                state = (x @ x.conj().T) / np.linalg.norm(x)**2
                position = np.arange(width) + rng.uniform(-.5, .5, width)
                scores.append(change(state, position, int(rng.integers(width - 1)), error))
    if max(scores) > 1e-7:
        raise ArithmeticError("Local moment inequality violated")
    return dict(cases=len(scores), largest_excess=float(max(0., max(scores))))


def argument():
    return [
        "Нормируем tr W=1. Пусть H(W)=−tr W ln W, R=√W и J(W,X)=Σᵢⱼ (xᵢ−xⱼ)²|Rᵢⱼ|² "
        "для диагональной X. Вначале xᵢ=i, H=J=0. Перед обратным вращением на i,i+1 переносим "
        "метку каждого из этих двух узлов в i+1/2 непосредственно перед его дефазировкой. "
        "На каждом шаге |xᵢ−i|≤1/2. После двух переносов вращение коммутирует с X и сохраняет J,H.",
        "Для одного затронутого узла k с приращением δ обозначим полное удаление его связей через П. "
        "Канал W′=(1−e)W+e ПW. Вычтем из меток новую координату узла k. Теперь X′=diag(0,D), "
        "У R первая строка (a,v†), нижние блоки v и C, p=‖v‖². Перенос метки меняет J на −4δ v†Dv−2δ²p. "
        "Если p=0, перенос и канал ничего не меняют в J.",
        "Корень ПW на оставшихся узлах равен C+F=√(C²+vv†), F≥0 по операторной монотонности "
        "корня. Для G=2C+F имеем FG+GF=2vv†, tr FG=p. Формула J=2 tr(X²W−XRXR) даёт "
        "J(W,X′)−J(ПW,X′)=2 tr DFDG. По Коши для √F D√G и √F√G получаем "
        "tr DFDG ≥ (Re tr DFG)²/p=(v†Dv)²/p.",
        "При фиксированной X′ функционал J выпуклый по W по теореме Либа для показателей 1/2,1/2. "
        "Поэтому потеря при частичной дефазировке не меньше 2e(v†Dv)²/p. После добавления изменения "
        "метки и максимизации квадратичной функции от v†Dv получаем ΔJ≤2δ²p(1−e)/e при e>0.",
    ]


def conclusion():
    return [
        "По вогнутости энтропии ΔH≥e(H(ПW)−H(W))=e D(W‖ПW)≥2ep. Действительно, след с ln(ПW) "
        "зависит лишь от диагональных блоков. Носитель W содержится в носителе ПW. Для состояний "
        "ρ,σ с таким включением D(ρ‖σ)≥−2 ln tr √ρ√σ по Йенсену с весами "
        "ρᵢ|⟨i|j⟩|² в двух собственных базисах, применённому к √(σⱼ/ρᵢ) на ρᵢ>0. "
        "Далее −2 ln tr √ρ√σ≥‖√ρ−√σ‖²_F. Для ПW два исчезнувших блока корня уже дают 2p.",
        "Итак, e²ΔJ≤(1−e)δ²ΔH. Так как |δ|≤1, суммирование по всей программе даёт "
        "J≤(1−e)H(W)/e²≤(1−e)ln b/e². Глубина произвольна. В этой оценке H(W) — энтропия "
        "одночастичной матрицы приёмника. В колонке gain приведена иная величина, отклик на единицы.",
        "Из W=R² имеем S≤Σₖ(Σᵢ|Rᵢₖ|)². При s>0 сумма (1+(xᵢ−xₖ)²/s²)⁻¹ по i не больше "
        "3+πs, так как |xᵢ−xₖ|≥|i−k|−1 и хвост ряда ограничивается интегралом. Взвешенное "
        "неравенство Коши даёт S≤(3+πs)(1+J/s²). При s=√(1+J) получаем S=O_e(√(1+H(W))).",
        "В частности, для любого фиксированного e>0 имеем S=O_e(√(1+ln b)). Это улучшает общую "
        "границу последовательного бюджета до Ω_e(L^(7/3)/ln L). Если энтропия W ограничена "
        "независимо от L, логарифм исчезает. При e=0 этот аргумент не даёт ограничения.",
    ]


def convexity():
    return [
        "Частный случай теоремы Либа можно получить напрямую. На пространстве матриц со скалярным "
        "произведением Гильберта и Шмидта рассмотрим коммутирующие положительные операторы "
        "A(Y)=WY и B(Y)=YW при W>0. Тогда tr X√W X√W=⟨X,√(AB)X⟩ для эрмитовой X.",
        "В общем собственном базисе √(AB)=π⁻¹∫₀^∞ t^(−1/2)(A⁻¹+tB⁻¹)⁻¹ dt. Формула сводится "
        "к скалярному интегралу ∫₀^∞ du/(√u(1+u))=π. Квадратичная форма подынтегрального "
        "оператора без весового множителя равна минимуму ⟨Y,AY⟩+⟨Z,BZ⟩/t по Y+Z=X. "
        "Это проверяется покоординатной минимизацией в том же базисе.",
        "Минимум линейных по W выражений вогнут. Интегрирование сохраняет вогнутость, "
        "а для вырожденной W достаточно предела W+εI при ε↓0. По формуле для J отсюда "
        "следует нужная выпуклость. Также √C монотонен по порядку положительных матриц, "
        "что следует интегрированием C(C+tI)⁻¹=I−t(C+tI)⁻¹ с весом t^(−1/2)/π.",
    ]
