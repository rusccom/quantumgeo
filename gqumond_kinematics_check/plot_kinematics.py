"""A four-panel scientific comparison of NGC2403 velocity-field diagnostics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).parent / "results"
SCALE = 3.16e3 / 206264.80624709636
BLUE, ORANGE, PURPLE = "#007C91", "#D67821", "#64449B"
INK, GREY = "#263446", "#8A939F"


def read_inputs():
    data = json.loads((RESULTS / "ring_analysis.json").read_text(encoding="utf-8"))
    datasets = {row["id"]: [ring for ring in row["rings"] if ring["status"] == "ok"
                            and ring["radius_arcsec"] * SCALE <= 8] for row in data["datasets"]}
    residual = json.loads((RESULTS / "residual_diagnostics.json").read_text(encoding="utf-8"))
    previous = next(row for row in residual["scenarios"] if row["scenario"] == "final")
    return datasets, previous


def configure_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.titleweight": "bold", "axes.labelsize": 10, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": "#B6BDC6", "pdf.fonttype": 42, "ps.fonttype": 42})


def values(rows, block, coefficient="c1"):
    radius = np.array([row["radius_arcsec"] * SCALE for row in rows])
    value = np.array([row[block]["coefficients_kms"][coefficient] for row in rows])
    return radius, value


def ring_line(axis, datasets, identifier, style):
    radius, speed = values(datasets[identifier], "circular")
    return axis.plot(radius, speed, linewidth=1.7, markersize=3.4, **style)


def axis_style(axis, title, ylabel, limits=(0, 8)):
    axis.set_title(title, loc="left", pad=12)
    axis.set(xlabel="Радиус при D = 3,16 Мпк, кпк", ylabel=ylabel, xlim=limits)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#DDE2E8", linewidth=0.7, zorder=0)
    axis.axvspan(2, 4, color="#9AA8B8", alpha=0.10, linewidth=0, zorder=0)
    axis.tick_params(labelsize=9, length=3)


def rotation_panel(axis, datasets, previous):
    points = previous["points"]
    radius = [row["radius_nominal_kpc"] for row in points]
    observed = [row["observed_nominal_km_s"] for row in points]
    error = [row["error_nominal_km_s"] for row in points]
    axis.errorbar(radius, observed, yerr=error, fmt="o", ms=3, color=GREY, ecolor="#C6CBD1",
                  elinewidth=0.8, capsize=0, label="SPARC: другая каталожная редукция", zorder=2)
    ring_line(axis, datasets, "theory_matched_snr8", {"color": PURPLE, "label": "GQUMOND: те же пиксели и кольца"})
    ring_line(axis, datasets, "moment1_matched_snr8", {"color": BLUE, "marker": "o", "label": "Moment 1: маска Peak SNR ≥ 8"})
    ring_line(axis, datasets, "peak_snr8", {"color": ORANGE, "marker": "s", "label": "Peak, SNR ≥ 8: круговые кольца"})
    axis_style(axis, "1. Наблюдения и модель на одних кольцах", "Скорость / коэффициент $c_1$, км/с")
    axis.set_ylim(15, 145)
    axis.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.94, edgecolor="none")
    axis.text(0.03, 0.94, "Кольца карты: i = 63°, PA = 123,7°", transform=axis.transAxes, fontsize=8.8)


def matched_difference(datasets, threshold):
    peak = {row["ring_index"]: row for row in datasets[f"peak_snr{threshold}"]}
    moment = {row["ring_index"]: row for row in datasets[f"moment1_matched_snr{threshold}"]}
    common = sorted(peak.keys() & moment.keys())
    radius = [peak[key]["radius_arcsec"] * SCALE for key in common]
    delta = [peak[key]["circular"]["coefficients_kms"]["c1"]
             - moment[key]["circular"]["coefficients_kms"]["c1"] for key in common]
    return radius, delta


def estimator_panel(axis, datasets):
    for threshold, color, marker in ((8, ORANGE, "s"), (12, PURPLE, "D")):
        radius, difference = matched_difference(datasets, threshold)
        axis.plot(radius, difference, color=color, marker=marker, ms=3.8, lw=1.7, label=f"SNR ≥ {threshold}")
    axis.axhline(0, color=GREY, lw=1, ls="--")
    axis_style(axis, "2. Peak - Moment 1: одинаковые пиксели", r"$\Delta c_1$, км/с")
    axis.legend(loc="upper right", frameon=False, fontsize=9)
    axis.text(0.03, 0.05, "Разность измерителей при одной геометрии;\nмаска Moment 1 совпадает с маской Peak.",
              transform=axis.transAxes, fontsize=8.8, va="bottom")
    axis.set_ylim(-2, 7)


def inclination_panel(axis, datasets, previous):
    for name, color, label in (("moment1_natural", BLUE, "Moment 1: круговые кольца"),
                               ("peak_snr8", ORANGE, "Peak SNR ≥ 8: круговые кольца")):
        rows = datasets[name]
        axis.plot([r["radius_arcsec"] * SCALE for r in rows], [r["tilted_circular"]["inclination_deg"] for r in rows],
                  color=color, marker="o", ms=3.3, lw=1.6, label=label)
    points = [r for r in previous["points"] if r["radius_nominal_kpc"] <= 8 and r["conditional_required_inclination_deg"] is not None]
    axis.scatter([r["radius_nominal_kpc"] for r in points], [r["conditional_required_inclination_deg"] for r in points],
                 color=GREY, s=17, marker="x", linewidth=0.9, label="Условный $i_{required}$ из SPARC")
    axis.axhline(63, color=INK, lw=1, ls=":", label="Исходный i = 63°")
    fitted = previous["parameters"]["inclination"]
    axis.axhline(fitted, color=PURPLE, lw=1, ls="--", label=f"Прежний fit: i = {fitted:.2f}°")
    axis_style(axis, "3. Наклоны: условные геометрические решения", "Наклон, градусы")
    axis.set_ylim(45, 92)
    axis.legend(loc="upper right", fontsize=8.1, frameon=True, framealpha=0.94, edgecolor="none")


def harmonics_panel(axis, datasets):
    rows = [row for row in datasets["moment1_natural"] if row["radius_arcsec"] * SCALE >= 2]
    radius, circular = values(rows, "circular")
    _, harmonic = values(rows, "harmonic")
    axis.plot(radius, harmonic - circular, color=INK, marker="o", ms=3.3, lw=2, label="$c_1^{harm} - c_1^{circ}$")
    for key, color, label in (("s1", BLUE, "$s_1$"), ("c3", PURPLE, "$c_3$")):
        _, coefficient = values(rows, "harmonic", key)
        axis.plot(radius, coefficient, color=color, marker="s", ms=3.1, lw=1.6, label=label)
    axis.axhline(0, color=GREY, lw=1, ls="--")
    axis_style(axis, "4. Гармоники и коэффициент вращения", "Коэффициент / разность, км/с", (2, 8))
    axis.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="none", fontsize=9)
    axis.text(0.03, 0.95, "Moment 1, i = 63°: разные угловые зависимости", transform=axis.transAxes, fontsize=8.8)
    axis.set_ylim(-8, 10)


def figure_notes(figure):
    figure.suptitle("NGC 2403: поле скоростей и происхождение расхождения", x=0.065, y=0.975,
                   ha="left", fontsize=18, fontweight="bold")
    figure.text(0.065, 0.939, "Та же модель массы и a₀. Затенённая область 2-4 кпк даёт 61% прежнего χ² NGC 2403.", fontsize=10.1)
    notes = ["Коэффициенты карт определены из v_LOS - v_sys = sin(i) [c₁ cosθ + s₁ sinθ + …]; v_sys = 132,8 км/с.",
             "Peak - максимум спектрального профиля: диагностический измеритель, не восстановленная круговая скорость.",
             "Наклоны круговых колец и i_required не доказывают искривление диска: i смешивается с c₃, PA с s₁.",
             "s₁ нельзя прибавлять к c₁. Кольца/секторы не независимы; их разброс не показан как доверительный интервал."]
    for index, note in enumerate(notes):
        figure.text(0.065, 0.119 - index * 0.018, note, fontsize=8.7, color=INK)
    figure.text(0.065, 0.025, "Данные: SPARC + THINGS. Методический контекст: de Blok et al. (2008), arXiv:0810.2100.",
                fontsize=8.3, color=GREY, url="https://arxiv.org/html/0810.2100")


def main():
    datasets, previous = read_inputs()
    configure_style()
    figure, axes = plt.subplots(2, 2, figsize=(14.6, 11.0))
    figure.subplots_adjust(left=0.065, right=0.98, bottom=0.205, top=0.88, wspace=0.22, hspace=0.39)
    rotation_panel(axes[0, 0], datasets, previous)
    estimator_panel(axes[0, 1], datasets)
    inclination_panel(axes[1, 0], datasets, previous)
    harmonics_panel(axes[1, 1], datasets)
    figure_notes(figure)
    destination = ROOT / "output" / "pdf" / "ngc2403_kinematics.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, facecolor="white")
    figure.savefig(RESULTS / "kinematics_comparison.png", dpi=220, facecolor="white")
    plt.close(figure)
    print(destination)


if __name__ == "__main__":
    main()
