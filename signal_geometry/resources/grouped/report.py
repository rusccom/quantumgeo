"""Audit the additional operation class separately from the original protocol."""

from collections import Counter

from . import circuit
from .compare import RULE, compare, references


def derivation():
    return [
        "Поворотами базиса переводим измерение Y и X на краях в измерение Z. Например, "
        "сначала S† и затем H для Y, только H для X. Остальные оси уже совпадают с Z. "
        "При обратном сопряжении CNOT переводит Z на цели в произведение Z цели и управления. "
        "Поэтому геометрия в circuit.py реализует исходное произведение для любого входа блока.",
        "Для q последовательных групп разность размеров не более единицы минимизирует максимальную "
        "длину при заданном q. Каждый сегмент длины n≥2 сворачивается с краёв за ⌈n/2⌉ слоёв. "
        "После первого слоя поворотов пар требуется b−q CNOT глубины ⌈b/(2q)⌉ при q<b и 0 при q=b.",
        "Относительно чтения всех b знаков контраст умножается на ((1−η)/(1−2p))^(b−q). "
        "При η≥2p и q<b он не растёт, требуемое число подготовок не уменьшается, а глубина "
        "строго больше. Это сравнение при одних и тех же времени, положении и поворотах.",
        "В grouped.csv ratio_low и ratio_high ограничивают отношение лучшего T исходных схем в окне "
        "к T группировки. Значения выше 1 выгодны группировке. Для любого времени работает более слабая "
        "нижняя оценка anytime_ratio_low. Флаг outside_excluded относится к меньшему достигнутому T. "
        "В joint.csv записаны полные параметры сравнения для четырёх исходных схем.",
    ]


def key(row):
    return row["size"], row["p"], row["eta"], row["tau"]


def overlap(first, joint):
    primary = {key(r): r for r in first if r["group"] == "all"}
    checked = 0
    for new in joint:
        if key(new) in primary:
            old = primary[key(new)]
            if max(old["lower"], new["lower"]) > min(old["cost"], new["cost"]):
                raise ArithmeticError("Disjoint cost intervals in repeated scenarios")
            checked += 1
    return checked


def verify():
    count = 0
    for size in RULE["sizes"]:
        width = size // 2 - 1
        for groups in range(1, width + 1):
            circuit.verify(width, groups)
            count += 1
    return count


def collect(results):
    controls = verify()
    joint = list(references())
    rows = [compare(r) for r in joint]
    results.update(joint=joint, grouped=rows)
    return dict(question=RULE["question"], model=RULE["extra"], costs=RULE["price"], scope=RULE["scope"],
                comparison=RULE["comparison"], derivation=derivation(), layouts_checked=controls,
                overlapping_cost_intervals=overlap(results["plans"], joint), cases=len(rows),
                winners=dict(Counter(r["winner"] for r in rows)), worst_gap=max(r["relative_gap"] for r in joint),
                grouped_faster_any_time=sum(r["anytime_ratio_low"] > 1 for r in rows))
