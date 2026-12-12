"""Show measured profiles and the two extrapolations on a single ring."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from xxz_tomography.geometry.storage import atomic_write

INK = "#162c42"
ARC = "#087d77"
CHORD = "#c34a24"


def draw_panel(ax, rows, key, heading):
    x = np.array([r["site"] / r["size"] for r in rows])
    near = np.array([r["region"] == "calibration" for r in rows])
    ax.axvspan(x[near].min(), x[near].max(), color="#e7edf4")
    ax.axvspan(x[~near].min(), x[~near].max(), color="#ecf6f1")
    for model, color in (("chord", CHORD), ("arc", ARC)):
        ax.plot(x, [r[key + "_" + model] for r in rows], color=color, lw=2.7)
    ax.scatter(x[::3], [r[key] for r in rows[::3]], s=13, color=INK, zorder=3)
    ax.set_title(heading, loc="left", fontsize=13, color=INK, pad=12, weight="bold")
    ax.grid(axis="y", color="#d3dfe9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xticks([1/8, 1/4, 5/16, 7/16], ["1/8", "1/4", "5/16", "7/16"])
    ax.set_xlabel("Расстояние вдоль кольца  r / L", color=INK, labelpad=9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=INK)


def save_figure(path, case):
    rows = case["profiles"]
    size = rows[0]["size"]
    fig = Figure(figsize=(12, 5.3), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.065, bottom=.22, top=.72, right=.978, wspace=.2)
    fig.text(.05, .91, f"Какой профиль предсказывает дальние точки?    XX · L = {size}",
             fontsize=18, color=INK, weight="bold")
    fig.text(.05, .845, "Серый участок — подбор параметров. Зелёный участок — проверка прогноза.",
             color="#436179", fontsize=11)
    left, right = fig.subplots(1, 2)
    draw_panel(left, rows, "S", "Энтропия блока, нат")
    draw_panel(right, rows, "t", "Время прихода сигнала, ℏ/J")
    handles = [Line2D([], [], lw=3, color=c) for c in (ARC, CHORD)]
    handles.append(Line2D([], [], marker="o", linestyle="", color=INK))
    fig.legend(handles, ["Дуга", "Хорда", "Расчёт"], loc="lower center", ncol=3, frameon=False, fontsize=11)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
