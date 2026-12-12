"""Separate fixed noise on larger rings from the inverse-width noise threshold."""

from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter

from xxz_tomography.geometry.storage import atomic_write

from ..active.figure import BLUE, DIM, INK, RED, TEAL, large, style
from .adjustment import EXTRA
from .settings import TARGET


def probability(value, _):
    return f"{100 * value:g}%".replace(".", ",")


def errors(ax, rows):
    style(ax, "Успех при фиксированном шуме", "Вероятность верного решения")
    for size, color in zip([128, 384, 512], [BLUE, TEAL, RED], strict=True):
        selected = [r for r in rows if r["size"] == size and r["error"] > 0]
        ax.semilogx([r["error"] for r in selected], [r["success_low"] for r in selected],
                    color=color, marker="o", lw=2, label=f"L = {size}")
    ax.axhline(TARGET, ls="--", color=INK, lw=1.2)
    ax.set_xticks([.0001, .001, .003, .01])
    ax.set_yticks([.5, .6, .7, .8, .9, .95, 1])
    ax.set(ylim=(.49, 1.01))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(probability))
    ax.set_xlabel("Вероятность деполяризации одного спина", color=DIM, labelpad=8)
    ax.legend(loc="lower left", frameon=False, labelcolor=INK, ncol=1)


def crossings(ax, rows):
    style(ax, "При каком шуме остаётся 95%", "Вероятность деполяризации одного спина")
    sizes = [r["size"] for r in rows]
    ax.loglog(sizes, [r["gamma95_limit"] / r["width"] for r in rows],
              color=RED, lw=2, label="Предел 0,08516 / b")
    ax.scatter(sizes, [r["error95"] for r in rows], color=TEAL, s=48, zorder=4, label="Расчёт при конечном L")
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_major_formatter(FuncFormatter(large))
    ax.yaxis.set_major_locator(FixedLocator([.0002, .0005, .001, .002, .005]))
    ax.yaxis.set_major_formatter(FuncFormatter(probability))
    ax.set_xlabel("Размер кольца L", color=DIM, labelpad=8)
    ax.legend(loc="lower left", frameon=False, labelcolor=INK)


def save(path, data):
    rows = [r for r in data["cases"] if r["source"] == "perfect" and r["p"] == EXTRA["readout"]
            and r["channel"] == "depolarize" and r["radius"] == 0]
    curve = [r for r in data["scaling"] if r["channel"] == "depolarize" and r["gamma"] == EXTRA["gamma"][0]]
    fig = Figure(figsize=(13.5, 6), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.095, bottom=.24, top=.73, right=.965, wspace=.34)
    fig.text(.05, .91, "Какой точности требуют парные операции с ростом кольца", color=INK, size=18, weight="bold")
    fig.text(.05, .84, "Одна подготовка, один выход, блок b = L/2 − 1. Время выставлено точно в нуле "
             "амплитуды возврата. Ошибка чтения 1%.", color=DIM, size=11)
    left, right = fig.subplots(1, 2)
    errors(left, rows)
    crossings(right, curve)
    fig.text(.05, .05, "Шум действует независимо на оба спина после каждой парной операции. "
             "Слева горизонтальная шкала логарифмическая, справа — обе шкалы.", color=DIM, size=10.6)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
