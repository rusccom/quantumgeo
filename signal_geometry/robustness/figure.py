"""Show the paired timing check with the original copy counts."""

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from xxz_tomography.geometry.storage import atomic_write

from ..active.figure import BLUE, DIM, GRID, INK, TEAL
from .settings import TARGET


def percent(value, _=None):
    return f"{100 * value:g}%".replace(".", ",")


def label(row):
    return f"{row['size']}   ·   {percent(row['p'])}"


def marks(ax, y, row):
    start, end = row["old_success"], row["success_at_old_n"]
    ax.plot([start, end], [y, y], color="#acbfce", linewidth=2.6, zorder=2)
    ax.scatter(start, y, color=BLUE, s=56, edgecolor="white", zorder=3)
    ax.scatter(end, y, color=TEAL, s=64, edgecolor="white", zorder=4)
    value = f"{100 * end:.3f}%".replace(".", ",")
    ax.annotate(value, (end, y), xytext=(8, 0), textcoords="offset points", color=TEAL,
                va="center", size=10, weight="bold")


def panel(ax, rows, title, limits):
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", color=INK, pad=15)
    ax.set(xlim=limits, ylim=(-.6, 5.6))
    ax.set_yticks(range(6), [label(r) for r in rows])
    ax.set_ylabel("Размер кольца  ·  ошибка чтения", color=DIM, labelpad=9)
    ax.xaxis.set_major_formatter(FuncFormatter(percent))
    ax.tick_params(length=0, pad=7, colors=DIM)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.axvline(TARGET, color=INK, lw=1.2, ls=(0, (4, 3)))
    for y, row in enumerate(rows):
        marks(ax, y, row)


def save(path, choices):
    fig = Figure(figsize=(13.8, 6.6), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.117, bottom=.26, top=.74, right=.965, wspace=.44)
    fig.text(.046, .91, "Как настройка ожидания меняет точность при том же числе копий",
             color=INK, size=18, weight="bold")
    fig.text(.046, .845, "Показана нижняя оценка для худшего из двух типов локального шума. "
             "Вероятность шума на спин 0,1%, систематический сдвиг до ±0,05 ℏ/J.", color=DIM, size=11)
    left, right = fig.subplots(1, 2)
    ordered = sorted(choices, key=lambda r: (r["p"], r["size"]), reverse=True)
    panel(left, [r for r in ordered if r["source"] == "joint"], "Исходные схемы", (.942, .953))
    panel(right, [r for r in ordered if r["source"] == "grouped"], "Чётность по группам", (.946, .98))
    keys = [Line2D([], [], marker="o", color=c, ls="", ms=7) for c in (BLUE, TEAL)]
    keys.append(Line2D([], [], color=INK, ls="--"))
    fig.legend(keys, ["Прежнее время", "Новое время", "Цель 95%"], loc="lower center",
               bbox_to_anchor=(.5, .098), ncol=3, frameon=False, labelcolor=INK, fontsize=11)
    fig.text(.046, .043, "Шкалы различаются. Поиск по 51 значению времени выполнен после основной проверки. "
             "Справа при L = 128 и ошибке 0,1% читаются все знаки без CNOT.", color=DIM, size=10.4)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
