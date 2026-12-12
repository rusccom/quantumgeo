"""Show a spurious counterpropagating peak and the size of the timing problem."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from xxz_tomography.geometry.storage import atomic_write

from .experiment import BASE, grid
from .metrics import DIRECTIONS, available
from .physics import observe

INK, DIM, GRID = "#122e45", "#49647b", "#dce6ec"
TEAL, RED, BLUE = "#00796e", "#c24424", "#255fab"


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", color=INK, pad=15)
    ax.set_ylabel(ylabel, color=DIM, labelpad=8)
    ax.tick_params(length=0, pad=6, colors=DIM)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.spines[:].set_visible(False)


def example(ax, row):
    style(ax, "Два пика в одном направлении", "Величина сигнала  × 10³")
    couplings, time, _ = grid(row)
    data = observe(couplings, time, np.array([row["r"]]))
    scaled = (data["current"] / data["speed"])[:, 0]
    left = .5 * (data["energy"][:, 0] - scaled)
    ax.axhline(0, color=DIM, lw=.8)
    ax.plot(time, 1000 * left, color=BLUE, lw=2.2, label="Канал q₋")
    ax.plot(time, 1000 * scaled, color=TEAL, lw=2.2, label="Ток I/v")
    ax.set(xlim=(55, 72), ylim=(-15, 35))
    ax.set_xticks(range(56, 73, 2))
    for k, color, label in (("left", RED, "Датчик"), ("image_left", INK, "Образ 3L")):
        x = row[k]
        ax.axvline(x, ymax=.89, color=color, ls="--", lw=1.5)
        ax.text(x, 32, f"{label}  {x:.2f}".replace(".", ","), color=color, ha="center", size=10)
    ax.set_xlabel("Время, ℏ/J₀", color=DIM, labelpad=9)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False, ncol=2, labelcolor=INK)


def residuals(rows, rank):
    for row in rows:
        key = sorted(DIRECTIONS, key=lambda k: row["image_" + k])[rank]
        if row[key] is not None:
            yield row[key] / row["image_" + key] - 1


def distribution(ax, rows):
    pairs = [r for r in rows if available(r)]
    style(ax, "Ошибка двух направлений", "Отклонение от времени образа")
    tol = BASE["relative_tolerance"]
    ax.axhspan(-tol, tol, color="#ddf3e8", label="Допуск ±5%")
    ax.axhline(0, color=TEAL, lw=.8)
    for i, label in enumerate(("Ранний", "Поздний")):
        y = sorted(residuals(pairs, i))
        ax.scatter(np.linspace(0, 100, len(y)), y, color=(BLUE, RED)[i], s=12, label=label, zorder=3)
    ax.set_xlabel("Процентиль ошибки среди найденных пиков", color=DIM, labelpad=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False, ncol=3, labelcolor=INK)


def save(path, rows, details):
    fig = Figure(figsize=(13, 6), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.075, bottom=.265, top=.73, right=.965, wspace=.30)
    fig.text(.05, .91, "Когда датчик отмечает встречный сигнал слишком рано", color=INK, size=19, weight="bold")
    fig.text(.05, .84, "Слева — пример при L = 80, α = 0,3 и r = +30. Справа — сравнение с двумя образами "
             "на утроенном кольце для всех новых размеров.", color=DIM, size=11)
    left, right = fig.subplots(1, 2)
    example(left, details["example"])
    distribution(right, rows)
    order = details["ordered"]
    missed = sum(order[k].get("missing", 0) for k in ("earlier", "later"))
    note = (f"Оба времени совпали с ориентирами в пределах 5% у {details['pair_matches']} из {order['pairs']} пар. "
            f"Пропущено пиков в этих парах — {missed}. Пропуски учтены как неудачи.")
    fig.text(.05, .035, note, color=DIM, size=10.5)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
