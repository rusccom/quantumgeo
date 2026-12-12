"""Show the support of the measurement and sensitivity to independent readout errors."""

from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter

from xxz_tomography.geometry.storage import atomic_write

from ..figure import BLUE, DIM, GRID, INK, RED, TEAL, large, style
from .readout import DESIGN


def layout(ax):
    ax.set_title("Какие спины измеряем при L = 12", loc="left", size=14, weight="bold", color=INK, pad=15)
    ax.set(xlim=(-.6, 6.6), ylim=(-1.5, 1.55))
    ax.set_axis_off()
    ax.plot([0, 6], [0, 0], color=GRID, lw=4)
    for x, label in enumerate(["π", "Y", "Z", "Z", "Z", "X", ""]):
        active = 0 < x < 6
        color = (TEAL if label == "Z" else BLUE) if active else GRID
        ax.scatter(x, 0, s=820, color=color, zorder=3)
        ax.text(x, 0, label, color="white" if active else INK, ha="center", va="center", weight="bold", size=13)
        ax.text(x, -.48, str(x), color=DIM, ha="center", size=10)
    for i in (1, 4):
        ax.plot([i, i, i+1, i+1], [.38, .56, .56, .38], color=DIM, lw=1.5)
        ax.text(i+.5, .76, "Поворот пары", ha="center", size=10, color=INK)
    ax.text(3, -1.02, "Произведение пяти знаков", color=INK, ha="center", weight="bold", size=13)
    ax.text(3, -1.36, "+1   →   состояние A          −1   →   состояние B", color=DIM, ha="center", size=11)


def sensitivity(ax, rows, errors):
    style(ax, "Как влияют ошибки считывания", "Вероятность верного решения")
    ax.semilogx([r["size"] for r in rows], [r["mixed"] for r in rows], color=INK, lw=2.3, label="Без ошибок")
    for p, color in zip(DESIGN["flip_probabilities"], (TEAL, BLUE, RED), strict=True):
        group = [r for r in errors if r["error"] == p]
        ax.plot([r["size"] for r in group], [r["success"] for r in group],
                color=color, lw=2.3, label=f"p = {100 * p:g}%".replace(".", ","))
    ax.set_ylim(.47, 1)
    ax.set_yticks([.5, .6, .7, .8, .9, .95])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_locator(FixedLocator([12, 32, 128, 512, 2048, 8192]))
    ax.xaxis.set_major_formatter(FuncFormatter(large))
    ax.set_xlabel("Размер кольца L, логарифмическая шкала", color=DIM, labelpad=9)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2, frameon=False, labelcolor=INK)


def save(path, rows, errors):
    fig = Figure(figsize=(13, 6.2), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.045, bottom=.31, top=.73, right=.965, wspace=.28)
    fig.text(.045, .91, "Как различить состояния за одну подготовку", color=INK, size=20, weight="bold")
    fig.text(.045, .84, "После поворота на π в узле 0 ждём 2,4048 ℏ/J. Затем преобразуем две пары "
             "и считываем L/2 − 1 спинов. На схеме показана половина кольца.", color=DIM, size=11)
    left, right = fig.subplots(1, 2)
    layout(left)
    sensitivity(right, rows, errors)
    fig.text(.045, .055, "Условная модель. Каждый знак меняется независимо с вероятностью p. "
             "Ошибки подготовки и динамики исключены. Случайный выбор даёт 50%.", size=10, color=DIM)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
