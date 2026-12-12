import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .arrival import bond_response, window_trace
from .settings import PRIMARY, RESULTS
from .storage import atomic_write, load_case


COLORS = {0.: "#17577d", 0.5: "#b2571e", 0.8: "#4b7861"}


def ratio_panels(axes, models):
    left, right = axes
    for delta, color in COLORS.items():
        rows = [r for r in models if r["delta"] == delta]
        sizes = [r["size"] for r in rows]
        excess = [r["entropy_ratio"] - np.sqrt(2) for r in rows]
        left.plot(sizes, excess, "o-", color=color, label=fr"$\Delta={delta:g}$")
        right.plot(sizes, [r["time_ratio"] for r in rows], "o-", color=color)
        right.fill_between(sizes, [r["time_ratio_low"] for r in rows],
                           [r["time_ratio_high"] for r in rows], color=color, alpha=0.11)
    left.set(yscale="log", title="Расстояние из запутанности", ylabel=r"$R_S-\sqrt{2}$")
    right.axhline(2, color="#555555", ls="--", label="Дуга  2")
    right.axhline(np.sqrt(2), color="#777777", ls=":", label=r"Хорда  $\sqrt{2}$")
    right.set(title="Время прихода импульса", ylabel=r"$t(L/2)\,/\,t(L/4)$")
    for axis in axes:
        axis.set(xlabel="Число спинов в кольце")
        axis.legend(frameon=False, loc="best")


def profile_panel(axis, profiles):
    rows = [r for r in profiles if r["size"] == 160 and r["delta"] == 0 and r["separation"] >= 2]
    separation = [r["separation"] / 160 for r in rows]
    series = (("arc", "Дуга", "#697381", "--"), ("chord", "Хорда", "#697381", ":"),
              ("entropy", "Запутанность", "#17577d", "-"), ("arrival", "Время", "#ad512a", "-"))
    for name, label, color, style in series:
        axis.plot(separation, [r[name + "_normalized"] for r in rows], style,
                  color=color, label=label, linewidth=2.2 if name in ("arc", "chord") else 1.4)
    axis.set(title=r"Профили при $L=160$, $\Delta=0$", xlabel=r"Доля окружности  $r/L$",
             ylabel=r"Отношение к значению при $r=L/4$")
    axis.legend(frameon=False, ncol=2)


def pulse_panel(figure, axis, profiles):
    size, delta = 24, 0.8
    raw = load_case(size, delta)
    time, receiver = window_trace(raw["time"], bond_response(raw["point_chi"]), (size, delta), PRIMARY[1])
    field = np.abs(receiver[:, 2:])
    field /= field.max(axis=0)
    mesh = axis.pcolormesh(time, np.arange(2, size // 2 + 1), field.T, cmap="cividis", shading="auto")
    rows = [r for r in profiles if r["size"] == size and r["delta"] == delta and r["separation"] >= 2]
    axis.plot([r["time_jinv"] for r in rows], [r["separation"] for r in rows],
              "o", ms=3.5, color="white", label="Первое достижение 25%")
    axis.set(title=r"Отклик при $L=24$, $\Delta=0{,}8$", xlabel=r"Время  $tJ/\hbar$", ylabel="Расстояние по кольцу, шаги")
    axis.legend(loc="lower right", fontsize=8, facecolor="#243249", labelcolor="white", framealpha=.85)
    figure.colorbar(mesh, ax=axis, label="Доля локального максимума")


def draw(tables):
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ratio_panels(axes[0], tables["models"])
    profile_panel(axes[1, 0], tables["profiles"])
    pulse_panel(figure, axes[1, 1], tables["profiles"])
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.grid(alpha=.21)
        axis.spines[["top", "right"]].set_visible(False)
    atomic_write(RESULTS / "geometry_and_signal.png", lambda stream: figure.savefig(stream, format="png", dpi=155))
    plt.close(figure)
