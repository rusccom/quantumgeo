"""Energy current from the two bonds meeting at a site. Positive means increasing index."""

import numpy as np

from ..inhomogeneous import _diagonalize, _energy_density, _propagate, _signed_bonds


def forward(values):
    return np.roll(values, -1, axis=-1)


def backward(values):
    return np.roll(values, 1, axis=-1)


def speed(couplings):
    return 2 / (1 / couplings + 1 / backward(couplings))


def derivative(state, bonds):
    return -.5j * (bonds * forward(state) + backward(bonds * state))


def energy_rate(wave, filled, occupancy, bonds):
    du, dv = derivative(wave, bonds), derivative(filled, bonds)
    left, dleft = 4 * occupancy * wave - 2 * filled, 4 * occupancy * du - 2 * dv
    right = forward(wave).conj()
    rate = dleft * right + left * forward(du).conj()
    rate -= 2 * (du * forward(filled).conj() + wave * forward(dv).conj())
    rate = rate.real * bonds
    return (backward(rate) + rate) / 2


def local_fields(parts, occupancy, bonds):
    filled, empty = parts
    wave = filled + empty
    cross = backward(4 * occupancy * wave - 2 * filled) * forward(wave).conj()
    cross -= 2 * backward(wave) * forward(filled).conj()
    current = .5 * backward(bonds) * bonds * cross.imag
    density = _energy_density(wave, filled, occupancy, bonds)
    rate = energy_rate(wave, filled, occupancy, bonds)
    residual = rate - .5 * (backward(current) - forward(current))
    return density, current, float(np.max(abs(residual)))


def observe(couplings, time, receivers):
    bonds = _signed_bonds(couplings)
    energy, modes, occupation, prior = _diagonalize(bonds)
    density = np.empty((len(time), len(receivers)))
    current = np.empty_like(density)
    errors = dict(continuity=0., total_energy=0.)
    for start in range(0, len(time), 256):
        block = slice(start, start + 256)
        phases = np.exp(-1j * np.outer(time[block], energy))
        e, flux, residual = local_fields(_propagate(phases, modes, 0), occupation, bonds)
        density[block], current[block] = e[:, receivers], flux[:, receivers]
        drift = float(np.max(abs(e.sum(axis=1) - prior["excess_energy"])))
        errors["continuity"] = max(errors["continuity"], residual)
        errors["total_energy"] = max(errors["total_energy"], drift)
    if not np.isfinite(density).all() or not np.isfinite(current).all() or max(errors.values()) > 1e-9:
        raise ArithmeticError("Invalid local current or energy balance")
    return dict(energy=density, current=current, speed=speed(couplings)[receivers], errors=errors)


def equations():
    return [
        "hⱼ — оператор энергии связи (j,j+1). Из уравнения Гейзенберга при ℏ=1 следует "
        "ḣⱼ=Iⱼ−Iⱼ₊₁, где Iⱼ=i[hⱼ₋₁,hⱼ]. Для eⱼ=(hⱼ₋₁+hⱼ)/2 имеем ėⱼ=(Iⱼ₋₁−Iⱼ₊₁)/2.",
        "В секторе N=L/2 коэффициент перехода tⱼ=Jⱼ/2 с дополнительным множителем (−1)^(N−1) "
        "на замыкающей связи. При P[a,b]=⟨c†_b c_a⟩ ток через узел j равен "
        "2 tⱼ₋₁ tⱼ Im P[j−1,j+1]. В основном состоянии ток равен нулю.",
        "В расчёте используются изменения P после поворота на π. Производная энергии найдена "
        "прямым дифференцированием амплитуд по уравнению Шрёдингера.",
        "Представление e=q₊+q₋ и I=v(q₊−q₋) соответствует двум компонентам одной скорости по модулю. "
        "Для фермионной дисперсии cos k групповая скорость −sin k зависит от импульса.",
    ]
