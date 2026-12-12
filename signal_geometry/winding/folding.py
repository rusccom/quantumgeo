"""Resolve winding classes on a threefold periodic cover of the XX ring."""

import numpy as np

from ..inhomogeneous import _diagonalize, _energy_density, _propagate, _signed_bonds, traces


def fold(amplitude, sign):
    left, middle, right = np.split(amplitude, 3, axis=1)
    return left + sign * middle + right


def block(phases, modes, occupancy, bonds):
    filled, empty = _propagate(phases, modes, 0)
    wave = filled + empty
    density = _energy_density(wave, filled, occupancy, bonds)
    size = len(bonds) // 3
    sign = np.sign(bonds[-1])
    small = bonds[:size].copy()
    small[-1] *= sign
    folded = _energy_density(fold(wave, sign), fold(filled, sign), .5, small)
    return folded, density.reshape(len(phases), 3, size)


def validate(data):
    if not all(np.isfinite(v) and v < 1e-9 for v in data.values()):
        raise ArithmeticError(f"Threefold cover check failed: {data}")


def control(original, cover, occupancy):
    ring = original["energy"]
    injection = original["diagnostics"]["excess_energy"]
    result = dict(occupancy_error=float(abs(occupancy - .5)), reconstruction=0., total_drift=0.,
                  initial_max=0., absolute_injection_difference=abs(injection - cover["excess_energy"]))
    return ring, injection - cover["excess_energy"], result


def compare_block(ring, folded, images, total, checks):
    reconstructed = float(np.max(abs(folded - ring)))
    drift = float(np.max(abs((ring - images.sum(axis=1)).sum(axis=1) - total)))
    checks["reconstruction"] = max(checks["reconstruction"], reconstructed)
    checks["total_drift"] = max(checks["total_drift"], drift)
    validate({"fold": reconstructed, "drift": drift, "occupancy": checks["occupancy_error"]})


def observe(couplings, time, receivers):
    original = traces(couplings, time)
    bonds = _signed_bonds(np.tile(couplings, 3))
    energy, modes, occupancy, cover = _diagonalize(bonds)
    ring, total, checks = control(original, cover, occupancy)
    channels = np.empty((len(time), 3, len(receivers)))
    for start in range(0, len(time), 256):
        sl = slice(start, start + 256)
        phases = np.exp(-1j * np.outer(time[sl], energy))
        folded, images = block(phases, modes, occupancy, bonds)
        compare_block(ring[sl], folded, images, total, checks)
        channels[sl] = images[:, :, receivers]
        if start == 0:
            checks["initial_max"] = float(np.max(abs(ring[0] - images[0].sum(axis=0))))
    return ring[:, receivers], channels, checks


def argument():
    return [
        "Пусть σ=(−1)^(L/2−1). У кольца 3L тот же знак. Для F xⱼ=xⱼ+σxⱼ₊ₗ+xⱼ₊₂ₗ имеем "
        "h_L F = F h_3L, включая замыкающую связь. Поэтому и P_L F = F P_3L для проекторов "
        "на отрицательные энергии. У обоих колец проверена ненулевая щель.",
        "Из F|0⟩=|0⟩ следует, что u=exp(−iht)|0⟩ и v=exp(−iht)P|0⟩ на L получаются свёрткой "
        "соответствующих амплитуд на 3L без дополнительной нормировки.",
        "Подрешёточная симметрия при половинном заполнении даёт P₀₀=1/2. После поворота на π "
        "изменение корреляционной матрицы равно 2uu†−2uv†−2vu†. Изменение энергии связи j равно "
        "Jⱼ Re(δPⱼ,ⱼ₊₁) с учётом знака на границе.",
        "Раскрываем произведения свёрнутых амплитуд для физически соседних узлов. Продолжение "
        "x[n+3L]=σ x[n] включает граничный знак один раз. Слагаемые с одинаковым номером копии "
        "дают sum. Остальные дают ring−sum. Это разделение путей по числу обходов по модулю 3.",
    ]
