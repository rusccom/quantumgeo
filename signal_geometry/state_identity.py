"""Ground-state projector of a half-filled XX ring with sinusoidal exchange."""

from math import cos, isfinite, pi, sin


_TOLERANCE = 1e-9


def _argument():
    return {
        "sector": "Чётное L ≥ 4, N=L/2, δ=π/L, Jⱼ=1+α sin(2δ(j+½)), |α|<1. На замыкающей связи "
                  "фермионный знак (−1)^(N−1). Поэтому k=(2n+1)δ при чётном N и k=2nδ при нечётном N. "
                  "Уровни ±π/2 лежат посередине между соседними k.",
        "blocks": "Из переходов Jⱼ/2 между соседями в базисе Фурье получаем hₖₖ=cos k. Гармоника m=1 "
                  "связывает только k и k±2δ с модулем элемента |α cos(k±δ)|/2. У переходов через "
                  "±π/2 он равен нулю. Подпространства cos k<0 и cos k>0 инвариантны.",
        "bound": "Оба cos(k±δ) имеют знак cos k или равны нулю. Сумма модулей вне диагонали строки "
                 "равна |α| cos δ |cos k| < |cos k|. По теореме Гершгорина блоки сохраняют знаки. "
                 "Из min |cos k|=sin δ следует ε[N]−ε[N−1] ≥ 2(1−|α| cos δ) sin δ при нумерации с нуля.",
        "state": "Все N занятых мод образуют прежнее отрицательное подпространство. Поэтому P=P₀, "
                 "основное состояние в этом секторе сохраняется с точностью до общей фазы. "
                 "Совпадение динамики из этого не следует.",
        "control": "Для m=2 сдвиг равен ±4δ. Доказательство для первой гармоники на этот случай "
                   "не распространяется. Обе нормы в таблицах вычислены по Фробениусу.",
    }


def _sources():
    return [
        {"reference": "H. Katsura (2011), Exact ground state of the sine-square deformed XY spin chain",
         "url": "https://arxiv.org/abs/1104.1721"},
        {"reference": "I. Maruyama, H. Katsura, T. Hikihara (2011), Sine-square deformation of free "
                      "fermion systems in one and higher dimensions",
         "url": "https://arxiv.org/abs/1108.2973"},
    ]


def _row(case):
    size, amplitude = case["size"], case["amplitude"]
    if not isinstance(size, int) or size < 4 or size % 2 or not abs(amplitude) < 1:
        raise ValueError("Expected even L ≥ 4 and |α| < 1")
    data = case["diagnostics"]
    gap = data["gap"]
    distance = data["projector_distance_to_uniform"]
    commutator = data["commutator_with_uniform"]
    if not all(map(isfinite, (gap, distance, commutator))) or min(distance, commutator) < 0 or gap <= 0:
        raise ValueError("Invalid spectral gap or matrix norm")
    row = dict(size=size, amplitude=amplitude, gap=gap, projector_distance=distance,
               commutator=commutator, within_tolerance=distance < _TOLERANCE)
    if case["mode"] == 1:
        delta = pi / size
        bound = 2 * (1 - abs(amplitude) * cos(delta)) * sin(delta)
        row.update(gap_lower_bound=bound, gap_margin=gap - bound)
    return row


def _summary(rows):
    if not rows:
        return dict(count=0, within_tolerance_count=0, all_within_tolerance=None, rows=[])
    passed = sum(row["within_tolerance"] for row in rows)
    distances = [row["projector_distance"] for row in rows]
    return dict(count=len(rows), within_tolerance_count=passed, all_within_tolerance=passed == len(rows),
                min_projector_distance=min(distances), max_projector_distance=max(distances),
                max_commutator=max(row["commutator"] for row in rows), rows=rows)


def report(cases):
    """Compare measured projectors with the uniform sea, separately for both harmonics."""
    groups = {1: [], 2: []}
    for case in cases:
        if case["family"] == "transport" and case["mode"] in groups:
            groups[case["mode"]].append(_row(case))
    first = _summary(groups[1])
    if groups[1]:
        first["min_gap_margin"] = min(row["gap_margin"] for row in groups[1])
    return dict(argument=_argument(), sources=_sources(), projector_tolerance=_TOLERANCE,
                criterion="||P−P₀||_F < projector_tolerance. Щель и ||[h,P₀]||_F приведены отдельно.",
                first_harmonic=first, second_harmonic=_summary(groups[2]))
