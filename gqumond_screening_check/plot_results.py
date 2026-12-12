"""Scientific figures for physical QUMOND shells and a fixed GQUMOND action."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def style_axis(axis):
    axis.set_xscale("log")
    axis.axhline(0, color="#A8B2B8", linewidth=0.8, zorder=0)
    axis.grid(axis="y", color="#E4E9EC", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#A8B2B8")
    axis.tick_params(colors="#35444D", length=4)


def radial_panel(axis, radial):
    rows, summary = radial["rows"], radial["summary"]
    radius = np.array([row["radius_au"] for row in rows])
    weight = np.array([row["dQ2_dlnr_s2"] / 1e-27 for row in rows])
    axis.plot(radius, weight, color="#176A82", linewidth=2.1, label="Физические слои QUMOND")
    axis.fill_between(radius, 0, weight, where=weight >= 0, color="#176A82", alpha=0.13)
    axis.fill_between(radius, 0, weight, where=weight < 0, color="#A24C54", alpha=0.30,
                      label="Отрицательный вклад", interpolate=True)
    axis.axvline(summary["newtonian_saddle_au"], color="#A17433", linewidth=1.1,
                 linestyle="--", label="Ньютоновская седловая точка")
    axis.set(xlim=(100, 1e5), xlabel="Расстояние от Солнца, а.е.",
             ylabel=r"$dQ_2/d\ln r$, $10^{-27}$ с$^{-2}$")
    axis.set_title("А. Где формируется солнечный квадруполь", loc="left", fontsize=11.5, pad=15)
    axis.text(0.03, 0.075, f"Суммарный Q₂ = {summary['Q2_s2'] / 1e-27:.2f} × 10⁻²⁷ с⁻²",
              transform=axis.transAxes, fontsize=9, color="#52646E")
    axis.legend(loc="upper left", frameon=False, fontsize=8.5, handlelength=2.5)


def observation_bands(axis, observation):
    center = observation["mean_s2"] / 1e-27
    sigma = observation["sigma_s2"] / 1e-27
    axis.axhspan(center - 3 * sigma, center + 3 * sigma, color="#98618D", alpha=0.13,
                  label="Cassini 2026: ±3σ", zorder=0)
    axis.axhspan(center - sigma, center + sigma, color="#98618D", alpha=0.26,
                  label="Cassini 2026: ±1σ", zorder=0)
    axis.axhline(center, color="#98618D", linewidth=0.8, zorder=1)


def threshold_marks(axis, results):
    observation = results["parameters"]["cassini"]
    for row in results.get("thresholds", []):
        length, sigma = row["ell_pc"], row["sigma_level"]
        if length <= 0 or sigma != 3:
            continue
        limit = (observation["mean_s2"] + sigma * observation["sigma_s2"]) / 1e-27
        axis.axvline(length, color="#A17433", linewidth=1, linestyle="--", alpha=0.85)
        axis.scatter([length], [limit], color="#A17433", s=28, zorder=4)
        axis.annotate(f"3σ: ℓ ≈ {length:.3g} пк", (length, limit), xytext=(7, 13),
                       textcoords="offset points", fontsize=8.5, color="#805A24")


def screening_panel(axis, results):
    scan = sorted((row for row in results["screening_scan"] if row["ell_pc"] > 0),
                  key=lambda row: row["ell_pc"])
    lengths = [row["ell_pc"] for row in scan]
    values = [row["Q2_s2"] / 1e-27 for row in scan]
    axis.plot(lengths, values, color="#176A82", linewidth=2.3, label="Выбранное действие GQUMOND")
    observation_bands(axis, results["parameters"]["cassini"])
    threshold_marks(axis, results)
    axis.set(xlim=(min(lengths), max(lengths)), xlabel="Дополнительный масштаб ℓ, пк",
             ylabel=r"$Q_2$, $10^{-27}$ с$^{-2}$")
    axis.set_title("Б. Солнечный эффект при изменении ℓ", loc="left", fontsize=11.5, pad=15)
    axis.legend(loc="upper right", frameon=False, fontsize=8.5, handlelength=2.5)


def figure_text(figure, results):
    parameters = results["parameters"]
    a0, external = parameters["a0_m_s2"] / 1e-10, parameters["g_external_m_s2"] / 1e-10
    figure.suptitle("Пространственный источник Q₂ и проверка масштабного подавления",
                    x=0.075, y=0.96, ha="left", fontsize=15, fontweight="semibold")
    figure.text(0.075, 0.90,
                 f"Фиксированы a₀ = {a0:.4f} × 10⁻¹⁰ м/с² и gₑₓₜ = {external:.2f} × 10⁻¹⁰ м/с²",
                 fontsize=10, color="#52646E")
    figure.text(0.075, 0.08,
                 r"Форма действия и нормировка $\mathcal{Q}(0)=0$ фиксированы; изменяется только ℓ."
                 "\n"
                 "Галактические кривые вращения для этого действия ещё не подогнаны. "
                 "Полосы Cassini показывают погрешность измерения.",
                 fontsize=9, color="#52646E", linespacing=1.6)


def save_figure(results, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
             "figure.facecolor": "white", "axes.facecolor": "white"}
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 2, figsize=(13.5, 6.5))
        figure.subplots_adjust(left=0.075, right=0.975, bottom=0.24, top=0.81, wspace=0.25)
        for axis in axes:
            style_axis(axis)
        radial_panel(axes[0], results["radial"])
        screening_panel(axes[1], results)
        figure_text(figure, results)
        for extension in ("png", "pdf"):
            figure.savefig(output / f"gqumond_screening_comparison.{extension}", dpi=220)
        plt.close(figure)
