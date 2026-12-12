"""Show the cost of the different readout choices in the primary scenario."""

from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter

from xxz_tomography.geometry.storage import atomic_write

from ..active.figure import BLUE, DIM, GRID, INK, RED, TEAL, large, style

SERIES = (("mode", "Один выход", BLUE), ("bare", "Строка", RED), ("pair", "Строка с поворотами", TEAL))


def trends(ax, rows):
    style(ax, "Время до решения с точностью 95%", "Общее время T, усл. ед.")
    for key, label, color in SERIES:
        selected = [r for r in rows if r["group"] == key]
        x = [r["size"] for r in selected]
        y = [r["cost"] for r in selected]
        ax.loglog(x, y, "o-", lw=2.2, ms=5, label=label, color=color)
    ax.set(xlim=(10, 585), ylim=(3, 170))
    ax.xaxis.set_major_locator(FixedLocator([12, 16, 32, 64, 128, 256, 512]))
    ax.yaxis.set_major_locator(FixedLocator([4, 8, 16, 32, 64, 128]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(large))
    ax.set_xlabel("Число спинов в кольце", color=DIM, labelpad=8)
    ax.legend(loc="upper left", handlelength=2.2, frameon=False, labelcolor=INK, fontsize=10)


def value(number):
    if number >= 1000:
        return large(number, 0)
    return f"{number:.2f}".replace(".", ",")


def comparison(ax, rows):
    ax.set_title("Кольцо из 512 спинов", color=INK, fontsize=14, fontweight="bold", loc="left", pad=15)
    ax.set(xlim=(0, 1), ylim=(-.6, 7.25))
    ax.axis("off")
    groups = ("pair", "bare", "mode", "width<=64", "width<=16", "width<=4", "site")
    labels = ("Строка с поворотами", "Строка", "Один выход", "Блок ≤ 64", "Блок ≤ 16", "Блок ≤ 4", "Один спин")
    titles = ("Схема или предел", "Копий", "Чтений", "Время T")
    cells(ax, 7, titles, DIM, "bold")
    for pos, (group, label) in enumerate(zip(groups, labels, strict=True)):
        row = next(r for r in rows if r["group"] == group and r["size"] == 512)
        data = (label, large(row["copies"], 0), large(row["total_readings"], 0), value(row["cost"]))
        ax.axhline(6.5 - pos, lw=.8, color=GRID)
        cells(ax, 6 - pos, data, TEAL if pos == 0 else INK, "bold" if pos == 0 else "normal")


def cells(ax, y, row, color, weight):
    for x, label in zip((0, .58, .77, 1), row, strict=True):
        ax.text(x, y, label, ha="right" if x else "left", va="center", color=color, size=11, weight=weight)


def save(path, plans):
    rows = [r for r in plans if r["scenario"] == "primary"]
    fig = Figure(figsize=(13.5, 6), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.075, bottom=.245, top=.73, right=.96, wspace=.23)
    fig.text(.05, .91, "Как выбрать измерение при ошибке чтения 0,1%", color=INK, size=19, weight="bold")
    fig.text(.05, .84, "Независимые ошибки каждого знака. Парные операции идеальны. На одну подготовку "
             "уходит 1 единица времени плюс ожидание и по 1 за слой операций.", color=DIM, size=10.6)
    left, right = fig.subplots(1, 2)
    trends(left, rows)
    comparison(right, rows)
    fig.text(.05, .086, "Строка перемножает знаки всех спинов блока. Повороты на её концах выполняются "
             "параллельно. Схема с одним выходом переносит сигнал к центру.", color=DIM, size=10.4)
    fig.text(.05, .038, "Слева обе шкалы логарифмические. В таблице приведены суммарные затраты. "
             "Для ограниченной ширины выбрана самая быстрая из четырёх схем.", color=DIM, size=10.4)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
