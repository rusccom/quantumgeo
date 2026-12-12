"""Two different criteria for extra rotations under angle errors."""

import numpy as np
from matplotlib.figure import Figure

from xxz_tomography.geometry.storage import atomic_write

from ..active.figure import DIM, INK
from .channel import PLAN


def panel(ax, rows, key, title, scale):
    denominator, color = scale
    columns = PLAN["bits"]
    jitter = PLAN["jitter"]
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", color=INK, pad=13)
    for i, delta in enumerate(jitter):
        for j, bits in enumerate(columns):
            counts = [r[key] for r in rows if r["bits"] == bits and r["jitter"] == delta]
            if len(counts) != denominator:
                raise ArithmeticError("Unexpected cell size")
            score = sum(counts)
            face = color if score > 0 else "#f0f3f6"
            alpha = .26+.74*score/denominator if score > 0 else 1
            ax.fill_between([j-.484, j+.484], i-.48, i+.48, color=face, alpha=alpha, lw=0)
            ax.text(j, i, str(score), ha="center", va="center", size=13,
                    color="white" if alpha > .67 and score else INK, weight="bold" if score else "normal")
    ax.set(xlim=(-.5, len(columns)-.5), ylim=(len(jitter)-.5, -.5))
    ax.set_xticks(np.arange(len(columns)), labels=columns)
    ax.set_yticks(np.arange(len(jitter)), labels=[f"±{v:g}".replace(".", ",") if v else "0" for v in jitter])
    ax.set_xlabel("Бит на угол", color=DIM, labelpad=9)


def save(path, tables):
    fig = Figure(figsize=(12, 5.25), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.086, right=.965, top=.694, bottom=.242, wspace=.26)
    fig.text(.028, .911, "Как часто дополнительные повороты дают выигрыш", color=INK, weight="bold", size=18)
    fig.text(.028, .836, "Строки показывают ошибку исполнения в радианах. В каждой ячейке указано число "
             "выигрышей на заданной сетке.", color=DIM, size=11)
    left, right = fig.subplots(1, 2)
    panel(left, tables["frozen"], "win", "Выше отклик H  ·  из 15 сравнений", (15, "#075e70"))
    panel(right, tables["all_widths"], "faster", "Меньше время T  ·  из 9 сравнений", (9, "#195391"))
    for ax in (left, right):
        ax.tick_params(length=0, pad=8, colors=DIM)
        ax.spines[:].set_visible(False)
    fig.text(.028, .055, "Слева — прежние раунды без перенастройки. Справа — один добавочный поворот, "
             "для обеих схем заново выбраны углы и ширина от 3 до 32.", color=DIM, size=9.6)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
