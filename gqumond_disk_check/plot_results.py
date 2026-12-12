"""Scientific rotation-curve and screened-action comparison for three observed disks."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"observed": "#293C46", "fixed": "#9BA8AD", "qumond": "#166E87", "screened": "#BC683F"}


def style_axis(axis):
    axis.grid(color="#E5EAED", linewidth=.65)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#A8B3B8")
    axis.tick_params(colors="#35444D", length=3.5)
    axis.margins(x=.025)


def curve_lines(axis, galaxy):
    observed, fixed, fit = galaxy["observations"], galaxy["fixed"], galaxy["fit"]
    r = observed["radius_kpc"]
    axis.errorbar(r, observed["velocity_kms"], yerr=observed["error_kms"], fmt="o",
                  color=COLORS["observed"], ecolor="#B1BBC0", markersize=3.2,
                  elinewidth=.8, capsize=1.7, zorder=4, label="Наблюдения SPARC ±1σ")
    axis.plot(r, fixed["qumond_km_s"], color=COLORS["fixed"], linewidth=1.3,
              linestyle=":", label="QUMOND, Υ* = 0,5")
    axis.plot(r, fit["qumond_km_s"], color=COLORS["qumond"], linewidth=2.3,
              label="QUMOND, подобранное Υ*")
    axis.plot(r, fit["screened_km_s"], color=COLORS["screened"], linewidth=1.3,
              linestyle=(0, (5, 3)), label="GQUMOND, подобранное Υ*")


def fit_annotation(axis, galaxy):
    fit = galaxy["fit"]
    statistics = fit["screened_statistics"]
    ratio = statistics["chi2"] / statistics["point_count"]
    content = f"Υ* = {fit['mass_to_light']:.3f}   ·   χ²/N = {ratio:.2f}"
    content += f"\nСреднеквадратичный остаток: {statistics['rms_km_s']:.2f} км/с"
    axis.text(.97, .06, content, ha="right", va="bottom", transform=axis.transAxes,
              fontsize=8.7, color="#52646E", linespacing=1.55,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 3})


def rotation_panel(axis, galaxy):
    curve_lines(axis, galaxy)
    fit_annotation(axis, galaxy)
    observed = galaxy["observations"]
    highest = np.max(np.array(observed["velocity_kms"]) + np.array(observed["error_kms"]))
    highest = max(highest, np.max(galaxy["fixed"]["qumond_km_s"]))
    highest = max(highest, np.max(galaxy["fit"]["screened_km_s"]))
    axis.set_ylim(0, highest * 1.13)
    axis.set_ylabel("Скорость вращения, км/с")
    axis.set_title(galaxy["name"], loc="left", fontsize=12, fontweight="semibold", pad=9)


def difference_panel(axis, galaxy):
    radius = galaxy["observations"]["radius_kpc"]
    fixed = np.asarray(galaxy["fixed"]["delta_km_s"]) * 1e6
    fitted = np.asarray(galaxy["fit"]["delta_km_s"]) * 1e6
    axis.axhline(0, color="#9DADB5", linewidth=.8)
    axis.plot(radius, fixed, color=COLORS["fixed"], linestyle=":", linewidth=1.3)
    axis.plot(radius, fitted, color=COLORS["screened"], linewidth=2.1)
    axis.fill_between(radius, 0, fitted, color=COLORS["screened"], alpha=.10)
    axis.set_ylabel("ΔV = V(GQ) − V(Q), мм/с")
    axis.set_title(galaxy["name"], loc="left", fontsize=12, fontweight="semibold", pad=9)
    peak = np.max(np.abs(fitted))
    axis.text(.97, .94, f"max |ΔV| = {peak:.3g} мм/с", transform=axis.transAxes,
              ha="right", va="top", color="#935034", fontsize=9,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 3})
    low, high = min(np.min(fixed), np.min(fitted), 0), max(np.max(fixed), np.max(fitted), 0)
    span = max(high - low, 1e-5)
    axis.set_ylim(low - .17 * span, high + .28 * span)


def footer_text(results):
    prefix = "Подбирается только Υ* ∈ [0,1; 1,0]."
    if results["parameters"].get("a0_fitted", False):
        prefix = "Совместно подобраны общее a₀ и три Υ* ∈ [0,1; 1,0]."
    content = prefix + " Расстояние D, наклон i и гладкая трёхмерная геометрия фиксированы."
    content += "\nСлева линии QUMOND и GQUMOND практически совпадают. Справа 1 км/с = 10⁶ мм/с; серая линия: Υ* = 0,5."
    content += "\nχ²/N и остатки характеризуют условное сопоставление; малая поправка сама по себе не означает согласия с данными."
    return content


def figure_text(figure, results):
    parameters = results["parameters"]
    a0, ell = parameters["a0_m_s2"] / 1e-10, parameters["ell_pc"]
    figure.suptitle("Три наблюдаемых диска: кривые вращения и эффект нового масштаба",
                    x=.075, y=.973, ha="left", fontsize=16, fontweight="semibold")
    prefix = "Подобрано общее" if parameters.get("a0_fitted", False) else "Общие параметры:"
    figure.text(.075, .942, f"{prefix} a₀ = {a0:.4f} × 10⁻¹⁰ м/с²; ℓ = {ell:g} пк",
                 fontsize=10.5, color="#52646E")
    figure.text(.075, .913, "Сопоставление с наблюдениями", fontsize=11.3, color="#35444D")
    figure.text(.565, .913, "Разность моделей при одинаковом Υ*", fontsize=11.3, color="#35444D")
    figure.text(.075, .058, footer_text(results), fontsize=8.7, color="#52646E", linespacing=1.65)


def build_figure(results):
    galaxies = results["galaxies"]
    figure, axes = plt.subplots(len(galaxies), 2, figsize=(14, 12.7), squeeze=False)
    figure.subplots_adjust(left=.075, right=.975, bottom=.19, top=.88, hspace=.39, wspace=.30)
    for index, galaxy in enumerate(galaxies):
        rotation_panel(axes[index, 0], galaxy)
        difference_panel(axes[index, 1], galaxy)
        for axis in axes[index]:
            style_axis(axis)
            axis.set_xlabel("Радиус, кпк")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(.069, .121),
                  ncol=2, frameon=False, fontsize=9.5, columnspacing=3.0, handlelength=3)
    figure_text(figure, results)
    return figure


def make_figure(results, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    name = "gqumond_disk_joint_fit.pdf" if results["parameters"].get("a0_fitted", False) else "gqumond_disk_comparison.pdf"
    pdf = Path(__file__).parents[1] / "output" / "pdf" / name
    pdf.parent.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42,
             "figure.facecolor": "white", "axes.facecolor": "white"}
    with plt.rc_context(style):
        figure = build_figure(results)
        figure.savefig(output_path, dpi=220)
        figure.savefig(pdf, dpi=220)
        plt.close(figure)
    return {"png": str(output_path), "pdf": str(pdf)}
