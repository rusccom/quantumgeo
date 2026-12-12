"""Coherence for the four fixed schedules. These curves are not optimality bounds."""

from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter

from xxz_tomography.geometry.storage import atomic_write

from ..active.figure import BLUE, DIM, INK, RED, TEAL, large, style
from .circuits import PLAN

SERIES = (("tree", "Перенос к центру", TEAL, "o"), ("split", "Деление пополам", BLUE, "s"),
          ("regular", "Чередование пар", RED, "^"), ("sweep", "Проходы по цепи", "#8361a4", "D"))


def panel(ax, rows, error):
    rate = f"{100 * error:g}".replace(".", ",")
    style(ax, f"Дефазировка с вероятностью {rate}%", "Сумма модулей S")
    for name, label, color, marker in SERIES:
        selected = [r for r in rows if r["schedule"] == name and r["error"] == error]
        ax.loglog([r["width"] for r in selected], [r["mass"] for r in selected],
                  lw=2.2, label=label, color=color, marker=marker, ms=5.5)
    ax.set(xlim=(13, 620), ylim=(.87, 255))
    ax.xaxis.set_major_locator(FixedLocator(PLAN["widths"]))
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32, 64, 128]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(large))
    ax.set_xlabel("Число спинов в блоке", color=DIM, labelpad=8)


def save(path, rows):
    fig = Figure(figsize=(13, 6.4), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.085, bottom=.285, top=.73, right=.965, wspace=.28)
    fig.text(.05, .91, "Как меняется когерентность при разных порядках операций",
             color=INK, size=18, weight="bold")
    fig.text(.05, .845, "S — сумма модулей элементов матрицы приёмника. Чем она больше, тем выше "
             "допустимая верхняя граница сигнала одного выхода.", color=DIM, size=10.8)
    left, right = fig.subplots(1, 2)
    panel(left, rows, .01)
    panel(right, rows, .1)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .091),
               ncol=4, frameon=False, labelcolor=INK, fontsize=11)
    fig.text(.05, .038, "Обе шкалы логарифмические. Для чередования пар и проходов взято по одной "
             "реализации случайных углов на размер. Оптимизация по углам не проводилась.", color=DIM, size=10)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
