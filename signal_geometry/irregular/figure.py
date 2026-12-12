"""Plot relative changes in the experimentally optimized all-ones response."""

from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter

from xxz_tomography.geometry.storage import atomic_write

from ..active.figure import BLUE, DIM, INK, RED, TEAL, style
from .program import PLAN


def panel(ax, rows, schedule, title):
    style(ax, title, "Изменение отклика H, %")
    for error, color, marker in zip(PLAN["noise"], [TEAL, BLUE, RED], ["o", "s", "^"], strict=True):
        series = [r for r in rows if r["schedule"] == schedule and r["error"] == error]
        ax.plot([r["width"] for r in series], [100 * r["relative"] for r in series],
                label=f"Дефазировка {100*error:g}%", color=color, marker=marker, lw=2.2, ms=6)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(PLAN["widths"]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    ax.axhline(0, color=DIM, lw=1)
    ax.set_xlabel("Число спинов в блоке", color=DIM, labelpad=8)


def save(path, rows):
    fig = Figure(figsize=(12, 6), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.091, bottom=.297, top=.73, right=.965, wspace=.3)
    fig.text(.046, .91, "Помогают ли повторные операции превзойти дерево переноса?",
             color=INK, fontsize=17, weight="bold")
    fig.text(.046, .843, "За ноль принят отклик лучшей моды того же дерева. Шкалы по вертикали различаются.",
             color=DIM, fontsize=11)
    left, right = fig.subplots(1, 2)
    panel(left, rows, "rounds", "Случайные раунды и дерево")
    panel(right, rows, "nested", "Расширяющиеся проходы")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .091),
               ncol=3, frameon=False, labelcolor=INK, fontsize=11)
    fig.text(.046, .048, "Поиск с двух начальных точек, до 55 итераций. В левом сравнении также доступно "
             "исходное дерево. Время операций в H не входит.", color=DIM, fontsize=9.6)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
