"""Show the preset sampling times and the independent-copy cost of a single spin."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter

from xxz_tomography.geometry.storage import atomic_write

from .front import images

INK, DIM, GRID = "#152e45", "#486176", "#dce6ec"
TEAL, RED, BLUE = "#00796e", "#c24424", "#255fab"


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", color=INK, pad=15)
    ax.set_ylabel(ylabel, color=DIM, labelpad=7)
    ax.tick_params(which="both", length=0, pad=6, colors=DIM)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.spines[:].set_visible(False)


def waves(ax, rows):
    style(ax, "Вероятность верного решения", "Один спин, одна подготовка")
    time = np.linspace(0, 76, 1521)
    for size, color in ((64, BLUE), (128, TEAL), (256, RED)):
        row = next(r for r in rows if r["size"] == size)
        selected = time <= row["preset_time"] + size**(1 / 3)
        p = .5 + images(size // 4, time[selected])**2
        ax.plot(time[selected], p, lw=2.3, color=color, label=f"L = {size}")
        ax.scatter(row["preset_time"], row["single"], s=42, color=color, zorder=4)
    ax.set(xlim=(0, 76), ylim=(.497, .578))
    ax.set_yticks([.50, .52, .54, .56])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Время после поворота на π/2, ℏ/J", color=DIM, labelpad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False, ncol=3, labelcolor=INK)


def large(value, _):
    return f"{value:,.0f}".replace(",", " ")


def cost(ax, rows):
    style(ax, "Сколько копий нужно для точности 95%", "Число независимых подготовок")
    size = [r["size"] for r in rows]
    ax.loglog(size, [r["copies_estimate"] for r in rows], lw=2.4, color=TEAL, label="Прогноз  ∝ L⁴ᐟ³")
    ax.scatter(size, [r["copies"] for r in rows], color=INK, s=22, zorder=3, label="Биномиальный расчёт")
    for r in rows:
        if r["size"] in (64, 1024, 8192):
            ax.annotate(large(r["copies"], 0), (r["size"], r["copies"]), color=INK, fontsize=10,
                        xytext=(-7, 7), textcoords="offset points", ha="right", weight="bold")
    ax.set(ylim=(8, 220000), xlim=(6, 12500))
    ax.xaxis.set_major_locator(FixedLocator([8, 32, 128, 512, 2048, 8192]))
    ax.yaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000, 100000]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(large))
    ax.set_xlabel("Размер кольца L", color=DIM, labelpad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False, ncol=2, labelcolor=INK)


def save(path, rows):
    fig = Figure(figsize=(13, 6), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.075, bottom=.265, top=.73, right=.965, wspace=.34)
    fig.text(.05, .91, "Как различить два состояния по отклику одного спина", color=INK, size=19, weight="bold")
    fig.text(.05, .84, "Считывание на четверти кольца. Точки слева отмечают время, выбранное по теории "
             "до расчёта. Угадывание без измерения даёт 50%.", color=DIM, size=11)
    left, right = fig.subplots(1, 2)
    waves(left, rows)
    cost(right, rows)
    fig.text(.05, .035, "Каждая копия подготовлена в одном и том же неизвестном состоянии A или B. "
             "Идеальные измерения. Справа обе шкалы логарифмические.", color=DIM, size=10.5)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
