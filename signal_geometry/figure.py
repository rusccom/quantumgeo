"""Plot measured first arrivals and out-of-sample errors of the shared clock."""

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from xxz_tomography.geometry.storage import atomic_write

INK, DIM, GRID = "#132b43", "#49647a", "#dce6ec"
POINT, BOND, ENERGY = "#2465aa", "#047b6d", "#bc4523"
CHANNELS = {"bond": ("Пара узлов", BOND), "point": ("Один узел", POINT), "energy": ("Энергия", ENERGY)}


def style(ax, title, y_label):
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", color=INK, pad=13)
    ax.set_ylabel(y_label, color=DIM, labelpad=8)
    ax.tick_params(length=0, pad=6, colors=DIM)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.spines[:].set_visible(False)


def split(ax, rows):
    style(ax, "Один узел  ·  L = 192, α = 0,6", "Время первого пика, ℏ/J₀")
    data = [r for r in rows if r["size"] == 192 and r["channel"] == "point"
            and r["mode"] == 1 and r["amplitude"] == .6 and not r["calibration_radius"]]
    for sign, color, label in ((1, POINT, "+r"), (-1, BOND, "−r")):
        part = [r for r in data if sign * r["r"] > 0]
        x = [abs(r["r"]) for r in part]
        ax.plot(x, [r["weighted"] for r in part], color=color, lw=2.7, label=f"Прогноз {label}")
        ax.scatter(x, [r["observed"] for r in part], color=INK, s=12, zorder=4)
    ax.plot(x, [r["arc"] for r in part], "--", color="#8497a7", label="Обычная дуга", lw=1.9)
    ax.scatter([], [], color=INK, s=13, label="Расчёт")
    ax.set_xticks(range(60, 85, 4))
    ax.set_xlabel("Число шагов от источника, |r|", color=DIM, labelpad=9)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False, ncol=2, labelcolor=INK)


def errors(ax, rows):
    style(ax, "Точность по всем 36 сравнениям", "RMSE / среднее время")
    ax.axhspan(0, 5, color="#e2f4ee")
    ax.axhline(5, color=BOND, lw=1.1, ls="--")
    ax.text(5.95, 5.4, "допуск 5%", color=BOND, size=9, ha="right")
    for i, (k, (_, color)) in enumerate(CHANNELS.items()):
        group = [r for r in rows if r["channel"] == k and r["primary"] and r["mode"] == 1]
        marks(ax, group, color, (i - 1) * .22)
    ax.set_xticks(range(6), sorted({r["size"] for r in rows}))
    ax.set_ylim(0, 22)
    ax.set_xlim(-.58, 6)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Число узлов L", color=DIM, labelpad=9)
    handles = [Line2D([], [], lw=3, color=c, label=name) for name, c in CHANNELS.values()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False,
              ncol=3, labelcolor=INK, columnspacing=1.3, handlelength=1.3)


def marks(ax, rows, color, offset):
    sizes = sorted({r["size"] for r in rows})
    for r in rows:
        first = r["amplitude"] == .3
        x = sizes.index(r["size"]) + offset + (-.045 if first else .045)
        if r["complete"]:
            ax.scatter(x, 100 * r["relative"], s=36, color=color, marker="o" if first else "^", zorder=4)


def save(path, results):
    fig = Figure(figsize=(13, 6.4), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.07, bottom=.294, top=.756, right=.965, wspace=.28)
    fig.text(.05, .91, "Как сила связей меняет время прихода сигнала", color=INK, size=20, weight="bold")
    fig.text(.05, .85, "XX-кольца с первой гармоникой. Время пути предсказано по сумме 1/J на связях. "
             "Калибровка только по однородным кольцам.", color=DIM, size=11)
    left, right = fig.subplots(1, 2)
    split(left, results["transport_sites"])
    errors(right, results["transport"])
    fig.text(.55, .093, "●   α = 0,3      ▲   α = 0,6", color=INK, size=10)
    fig.text(.05, .03, "Дальние точки в обе стороны, порог 0,0001. На L = 50 для энергии при α = 0,6 "
             "один пик не зарегистрирован за отведённое время.", size=10, color=DIM)
    atomic_write(path, lambda stream: fig.savefig(stream, format="png"))
