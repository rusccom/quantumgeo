"""Plot the achieved time ratios with small markers for residual search-window uncertainty."""

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from xxz_tomography.geometry.storage import atomic_write

from ...active.figure import DIM, INK, RED, TEAL
from .compare import RULE


def percent(value):
    return f"{100 * value:g}%".replace(".", ",")


def tile(ax, x, y, row):
    faster = row["winner"] == "grouped"
    color = TEAL if faster else RED
    ratio = row["ratio_high"]
    label = f"{ratio:.2f}".replace(".", ",")
    if faster and not row["outside_excluded"]:
        label += "*"
    ax.add_patch(Rectangle((x - .48, y - .46), .96, .92, color=color, alpha=.12))
    ax.text(x, y + .09, label, size=15, color=color, weight="bold", ha="center", va="center")
    ax.text(x, y - .22, f"q = {row['bits']}", size=10, color=DIM, ha="center", va="center")


def panel(ax, p, rows):
    ax.set_title(f"Ошибка чтения {percent(p)}", color=INK, fontsize=14, loc="left", weight="bold", pad=15)
    ax.set(xlim=(-.5, 3.5), ylim=(-.5, 2.5))
    ax.set_xticks(range(4), list(map(percent, RULE["eta"])))
    ax.set_yticks(range(3), [f"L = {v}" for v in reversed(RULE["sizes"])])
    ax.set_xlabel("Вероятность сбоя парной операции", color=DIM, labelpad=10)
    ax.tick_params(length=0, colors=DIM, pad=6, labelsize=10.5)
    ax.spines[:].set_visible(False)
    for row in rows:
        if row["p"] == p:
            tile(ax, RULE["eta"].index(row["eta"]), 2 - RULE["sizes"].index(row["size"]), row)


def save(path, rows):
    fig = Figure(figsize=(13, 6), dpi=140, facecolor="white")
    fig.subplots_adjust(left=.095, bottom=.26, top=.73, right=.965, wspace=.26)
    fig.text(.05, .91, "Когда стоит вычислять чётность в группах", color=INK, size=19, weight="bold")
    fig.text(.05, .84, "Время лучшей найденной исходной схемы делится на время схемы с группами. "
             "Цель в обоих случаях — 95% верных решений.", color=DIM, size=11)
    for ax, p in zip(fig.subplots(1, 2), RULE["p"], strict=True):
        panel(ax, p, rows)
    fig.text(.05, .106, "Выше 1 — быстрее с группами", color=TEAL, weight="bold", size=11)
    fig.text(.29, .106, "Ниже 1 — быстрее исходная схема", color=RED, weight="bold", size=11)
    fig.text(.57, .106, "q — число считываемых знаков на одну подготовку", color=DIM, size=10.5)
    fig.text(.05, .044, "Ожидание ограничено L/2. Звёздочкой отмечен выигрыш, который требует проверки "
             "при более долгом ожидании. CNOT принят за одну парную операцию.", color=DIM, size=10.2)
    atomic_write(path, lambda handle: fig.savefig(handle, format="png"))
