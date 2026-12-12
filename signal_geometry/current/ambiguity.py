"""Two stationary XX Slater determinants with equal local energy and current profiles."""

import numpy as np

_SIZE = 12
_SEA = (-11, -9, -7, 7, 9, 11)
_TOLERANCE = 1e-12


def _argument():
    return {
        "ring": "L=12, N=6, J=ℏ=1. Знак замыкающей связи (−1)⁵=−1. "
                "Моды exp(ikj)/√12 имеют k=nπ/12 с нечётным n, ε(k)=cos k и v(k)=−sin k.",
        "observables": "Энергия узла eⱼ=(hⱼ₋₁+hⱼ)/2, ток вправо Iⱼ=i[hⱼ₋₁,hⱼ]. "
                       "Одна занятая мода даёт ε(k)/12 и −sin(2k)/24=ε(k)v(k)/12 на каждом узле.",
        "transfer": "Перенос −π+θ → −θ даёт частицу и дырку с общей скоростью +sin θ. "
                    "Зеркальный перенос даёт скорость −sin θ. Избыток энергии пары равен 2 cos θ, "
                    "вклад в ток каждого узла равен ±sin(2θ)/12.",
        "states": "В A правая пара имеет θ=π/12, левая θ=5π/12. В B углы меняются местами.",
        "identity": "При θ=π/12 и 5π/12 имеем sin(2θ)=1/2. В обоих состояниях токи ±1/24 "
                    "взаимно уничтожаются. Энергии пар (√6+√2)/2 и (√6−√2)/2 меняются местами. "
                    "На каждом узле избыток энергии равен √6/12, полная средняя энергия равна −√2/12.",
        "time": "Каждый набор занятых мод задаёт чистое собственное состояние. "
                "Все эти средние постоянны во времени.",
    }


def _operators():
    sites = np.arange(_SIZE)
    bonds = np.zeros((_SIZE, _SIZE, _SIZE))
    bonds[sites, sites, (sites + 1) % _SIZE] = 0.5
    bonds[-1] *= -1
    bonds = bonds + bonds.transpose(0, 2, 1)
    previous = np.roll(bonds, 1, axis=0)
    current = 1j * (previous @ bonds - bonds @ previous)
    return bonds.sum(axis=0), (previous + bonds) / 2, current


def _projector(indices):
    phases = np.outer(np.arange(_SIZE), indices) * (np.pi / _SIZE)
    orbitals = np.exp(1j * phases) / np.sqrt(_SIZE)
    return orbitals @ orbitals.conj().T


def _profile(operators, projector):
    return np.einsum("jab,ba->j", operators, projector).real


def _pair(index, direction, operators):
    hole, particle = direction * (index - _SIZE), -direction * index
    change = _projector([particle]) - _projector([hole])
    energy = _profile(operators[1], change)
    current = _profile(operators[2], change)
    exact = (np.sqrt(6) + (1 if index == 1 else -1) * np.sqrt(2)) / 2
    error = max(np.max(abs(energy - exact / _SIZE)), np.max(abs(current - direction / 24)))
    return dict(hole=hole, particle=particle, excess_energy=float(energy.sum()),
                current_per_site=float(current.mean()), max_site_error=float(error))


def _state(right, left, operators):
    pairs = dict(right=_pair(right, 1, operators), left=_pair(left, -1, operators))
    indices = set(_SEA)
    for pair in pairs.values():
        indices.remove(pair["hole"])
        indices.add(pair["particle"])
    projector = _projector(sorted(indices))
    h, density, flux = operators
    energy = _profile(density, projector)
    current = _profile(flux, projector)
    errors = dict(projector=np.max(abs(projector @ projector - projector)),
                  number=abs(np.trace(projector) - 6),
                  stationarity=np.max(abs(h @ projector - projector @ h)),
                  energy=np.max(abs(energy + np.sqrt(2) / _SIZE)), current=np.max(abs(current)),
                  pair=max(pair["max_site_error"] for pair in pairs.values()))
    row = dict(occupied=sorted(indices), **pairs, site_energy=energy.tolist(),
               site_current=current.tolist(), max_errors={k: float(v) for k, v in errors.items()})
    return row, energy, current


def report():
    """Verify all 12 sites, including the two current operators crossing the boundary."""
    operators = _operators()
    a, ea, ia = _state(1, 5, operators)
    b, eb, ib = _state(5, 1, operators)
    gaps = dict(energy=float(np.max(abs(ea - eb))), current=float(np.max(abs(ia - ib))))
    errors = [*gaps.values(), *a["max_errors"].values(), *b["max_errors"].values()]
    if not all(error <= _TOLERANCE for error in errors):
        raise ArithmeticError("Stationary-state energy or current check failed")
    return dict(argument=_argument(), momentum_unit="π/12", sea=list(_SEA), A=a, B=b,
                max_site_difference=gaps, tolerance=_TOLERANCE,
                conclusion="Для произвольных состояний средние eⱼ и Iⱼ на всех узлах во все моменты "
                           "не определяют разложение избыточной энергии по знаку групповой скорости. "
                           "Выводов о пиках после локального поворота на π этот пример не даёт.")
