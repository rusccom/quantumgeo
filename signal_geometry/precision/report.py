"""Provide both the original comparison and the later width sensitivity analysis."""

import numpy as np

from . import jitter, obstruction, resolution
from .channel import PLAN


def counts(rows, fields):
    return {f: sum(int(row[f]) for row in rows) for f in fields}


def indicators(rows, fields):
    totals = counts(rows, fields)
    by_error = []
    for delta in PLAN["jitter"]:
        selected = [r for r in rows if r["jitter"] == delta]
        by_error.append(dict(jitter=delta, cases=len(selected), **counts(selected, fields)))
    return dict(cases=len(rows), **totals, by_error=by_error)


def describe(tables):
    physical = ("faster", "faster_than_ideal", "beats_bound", "faster_than_site")
    sensitivity = ("initial_faster", "faster", "faster_than_ideal")
    rows = tables["settings"]
    return dict(frozen=indicators(tables["frozen"], ("win", "beats_bound")),
                original=indicators(tables["costs"], physical),
                even=indicators(tables["widths"], sensitivity),
                all_widths=indicators(tables["all_widths"], sensitivity),
                original_programs=len(rows), original_unfinished=sum(not r["stopped"] for r in rows),
                largest_sweep_error=max(r["gap"] for r in rows),
                original_best=min(tables["costs"], key=lambda r: r["extra_vs_tree"]),
                even_best=min(tables["widths"], key=lambda r: r["relative"]),
                all_best=min(tables["all_widths"], key=lambda r: r["relative"]))


def packed(program):
    count = 2**program["bits"]
    row = program.copy()
    row["edges"] = " ".join(map(str, program["edges"]))
    for label in ("phase", "angles"):
        indices = np.rint(np.array(program[label])*count/(2*np.pi)).astype(int) % count
        row[label] = " ".join(map(str, indices))
    return row


def method():
    return [
        "Пусть X=αuv†+α*vu† — матрица контраста в блоке. Для дерева с модой f эффект "
        "W=(ff†)∘K, Kᵢⱼ=q^|Aᵢ△Aⱼ|, Aᵢ — множество операций на пути к выходу. Поэтому контраст "
        "tr(WX)=f†(K∘X)f. Максимум модуля равен спектральному радиусу K∘X. Это также верхняя "
        "граница для среднего в присутствии случайных углов, поскольку каждый исход реализует "
        "некоторую нормированную моду того же дерева. Другая форма дерева ею не ограничена.",
        "В файлах programs.csv и selected.csv углы и фазы записаны целочисленными индексами на "
        "окружности 2^bits. В обратной последовательности edges после шума применяется поворот "
        "R(θ)=[[cos θ,−sin θ],[sin θ,cos θ]] в сопряжении ΛR(θ)Λ†, где Λ=diag(exp(i·phase)). "
        "Для прямого опыта порядок обращается и каждая матрица заменяется на сопряжённую "
        "транспонированную. Фазы разрешено вынести в X. При поиске остаётся вещественная W.",
        "При ошибке ±δ связи пары с остальными узлами умножаются на cos δ сверх поворота. "
        "У вещественной симметричной матрицы на паре изотропная часть сохраняется, бесследная "
        "умножается на cos 2δ. Поэтому при фиксированных остальных углах цель имеет гармоники "
        "только первого и второго порядка. Коэффициенты получены из входной W и сопряжённого "
        "переноса X через оставшиеся шаги. Все узлы сетки проверяются на каждой координате.",
    ]


def scope():
    return [
        "frozen — прежний отклик H. В costs, additional и odd сравнивается время для одного "
        "физического бита на общей ширине. В widths и all_widths каждое семейство отдельно выбирает "
        "ширину среди чётных и среди всех проверенных соответственно. initial_faster относится "
        "к выбору из исходных трёх ширин. Отрицательная relative означает экономию времени. "
        "Сводка и CSV хранят условные единицы времени и радианы.",
        "Это детерминированная сетка параметров, доли выигрышей не являются вероятностями. "
        "Минимальное N округляется до нечётного и меняется скачками. Назначенные затраты, "
        "положение выхода, окно ширин, порядок ворот, фиксированный импульс и локальный поиск "
        "ограничивают сравнение. Для других размеров и цен вывод может измениться.",
        "Два дополнительных сравнения ширин сделаны после просмотра результатов. Теоремы об "
        "ограниченности и достаточной точности получены отдельно. Для произвольного единого "
        "конечного набора смесителей и всех расписаний при слабой дефазировке вопрос ещё открыт.",
    ]


def theory():
    return dict(grid=resolution.perturbation()+resolution.rounded()+resolution.signal(),
                execution=resolution.imperfect(), fixed_error=jitter.suppression()+jitter.narrow(),
                reduction=jitter.moments()+jitter.alphabet(),
                fixed_mixing=obstruction.argument()+resolution.recursive_bound()+resolution.exchange()+resolution.induction(),
                front="https://dlmf.nist.gov/10.19.E8")
