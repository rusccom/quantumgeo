"""Observed rotation curves and source-constrained nuisance parameter shifts."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gqumond_disk_check.plot_results import style_axis

ROOT = Path(__file__).parents[1]
COLORS = {"data": "#293C46", "baseline": "#97A5AF", "fit": "#146D83"}


def curve_lines(axis, baseline, fitted):
    observations = fitted["observations"]
    radius = observations["radius_kpc"]
    axis.errorbar(radius, observations["velocity_kms"], yerr=observations["error_kms"],
                  fmt="o", color=COLORS["data"], ecolor="#AFBCC3", markersize=3.2,
                  capsize=1.5, elinewidth=.8, zorder=4, label="Наблюдения SPARC ±1σ")
    axis.plot(radius, baseline["velocity_nominal_projection_km_s"],
              color=COLORS["baseline"], linewidth=1.7, linestyle=(0, (5, 3)),
              label="Подгонка при фиксированных D, i и HI")
    axis.plot(radius, fitted["velocity_nominal_projection_km_s"],
              color=COLORS["fit"], linewidth=2.1,
              label="Подгонка с неопределённостями D, i и HI")


def curve_panel(axis, baseline, fitted):
    curve_lines(axis, baseline, fitted)
    observed = fitted["observations"]
    curves = np.array([baseline["velocity_nominal_projection_km_s"],
                       fitted["velocity_nominal_projection_km_s"]])
    upper = np.max(np.array(observed["velocity_kms"]) + observed["error_kms"])
    axis.set_ylim(0, 1.14 * max(upper, np.max(curves)))
    axis.set_title(f"{fitted['name']}  ·  {len(observed['radius_kpc'])} точек",
                   loc="left", fontsize=12, fontweight="semibold", pad=10)
    content = f"χ² данных: {baseline['data_chi2']:.1f} → {fitted['data_chi2']:.1f}"
    content += f"\nRMS после подгонки: {fitted['rms_projected_to_nominal_km_s']:.2f} км/с"
    axis.text(.97, .06, content, transform=axis.transAxes, ha="right", va="bottom",
              fontsize=8.6, linespacing=1.5, color="#52646E",
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 3})
    axis.set_xlabel("Радиус при исходном расстоянии, кпк")
    axis.set_ylabel("Скорость при исходном\nнаклоне, км/с")


def pull_labels(axis, pulls):
    for index, value in enumerate(pulls):
        offset = .1 if value >= 0 else -.1
        alignment = "left" if value >= 0 else "right"
        axis.text(value + offset, index, f"{value:+.2f}σ", ha=alignment,
                  va="center", fontsize=9, color="#35444D")


def pull_panel(axis, galaxy, limit):
    pulls, parameters = np.array(galaxy["prior_pulls"]), galaxy["parameters"]
    axis.axvspan(-1, 1, color="#E5F0ED", zorder=0)
    axis.axvline(0, color="#80979F", linewidth=.8)
    axis.barh(np.arange(4), pulls, height=.51, color=COLORS["fit"], alpha=.9)
    pull_labels(axis, pulls)
    axis.set_yticks(np.arange(4), ["log₁₀ Υ*", "Расстояние D", "Наклон i", "Поток HI"])
    axis.set_xlim(-limit, limit)
    axis.set_ylim(3.7, -.7)
    axis.set_xlabel("Сдвиг относительно исходной оценки, σ")
    title = f"D = {parameters['distance']:.3f} Мпк   ·   i = {parameters['inclination']:.2f}°"
    axis.set_title(title, loc="left", fontsize=10.5, fontweight="semibold", pad=10)
    axis.text(.98, .025, f"Штраф априорных ограничений: {np.dot(pulls, pulls):.2f}",
              transform=axis.transAxes, ha="right", va="bottom", fontsize=8,
              color="#52646E")


def header_text(figure, baseline, fitted):
    figure.suptitle("Три галактики: подгонка с неопределённостями наблюдений",
                    x=.085, y=.97, ha="left", fontsize=16, fontweight="semibold")
    a0 = fitted["values"][0]
    line = f"Общее a₀ = {a0:.4f} × 10⁻¹⁰ м/с²; ℓ = 0,1 пк   ·   SPARC + THINGS"
    figure.text(.085, .94, line, fontsize=10.5, color="#52646E")
    line = f"χ² данных: {baseline['data_chi2']:.1f} → {fitted['data_chi2']:.1f}"
    line += f"     |     Априорный штраф: {baseline['prior_chi2']:.1f} → {fitted['prior_chi2']:.1f}"
    figure.text(.085, .915, line, fontsize=10, color="#35444D")
    figure.text(.085, .885, "Кривые в исходной системе наблюдений", fontsize=11)
    figure.text(.595, .885, "Сдвиги параметров; фон обозначает ±1σ", fontsize=11)


def footer_text(figure):
    content = "Совместная условная подгонка общего a₀ и параметров трёх галактик; априорные ограничения одинаковы в обоих расчётах."
    content += "\nШирины ограничений: log₁₀ Υ* = 0,1 dex вокруг Υ* = 0,5; D и i: ошибки SPARC; калибровка потока HI: 5%."
    content += "\nСлева предсказание умножено на sin(i)/sin(i₀); точки, ошибки скорости и шкала радиуса показаны при исходной геометрии."
    content += "\nСправа σ задаёт ширину принятого априорного ограничения. Оптимальные сдвиги не являются доверительными интервалами."
    content += "\nЭто не апостериорное распределение и не проверка всей SPARC; полная неопределённость формы газа и геометрии здесь не охвачена."
    figure.text(.085, .041, content, fontsize=8.7, color="#52646E", linespacing=1.65)


def build_figure(results):
    baseline = results["baseline"]
    fitted = results["final"] if "final" in results else results["nominal"]
    figure, axes = plt.subplots(3, 2, figsize=(14.5, 13.2), squeeze=False,
                                gridspec_kw={"width_ratios": [1.15, 1]})
    figure.subplots_adjust(left=.085, right=.965, bottom=.22, top=.85, hspace=.47, wspace=.35)
    limit = max(2.5, np.max(np.abs([g["prior_pulls"] for g in fitted["galaxies"]])) + 1.2)
    for index, galaxy in enumerate(fitted["galaxies"]):
        original = next(g for g in baseline["galaxies"] if g["name"] == galaxy["name"])
        curve_panel(axes[index, 0], original, galaxy)
        pull_panel(axes[index, 1], galaxy, limit)
        for axis in axes[index]:
            style_axis(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(.078, .133),
                  frameon=False, fontsize=9.1, handlelength=3.2)
    header_text(figure, baseline, fitted)
    footer_text(figure)
    return figure


def make_figure(results):
    png = ROOT / "gqumond_disk_check/results/nuisance_comparison.png"
    pdf = ROOT / "output/pdf/gqumond_disk_nuisance.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 9.3, "pdf.fonttype": 42,
             "figure.facecolor": "white", "axes.facecolor": "white"}
    with plt.rc_context(style):
        figure = build_figure(results)
        figure.savefig(png, dpi=200)
        figure.savefig(pdf, dpi=220)
        plt.close(figure)
    return {"png": str(png), "pdf": str(pdf)}


def main():
    source = ROOT / "gqumond_disk_check/results/nuisance_fit.json"
    print(json.dumps(make_figure(json.loads(source.read_text())), ensure_ascii=False))


if __name__ == "__main__":
    main()
