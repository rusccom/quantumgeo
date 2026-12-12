"""Scientific figure for the conditional QUMOND external-field calculation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _observation_bands(ax, observations):
    for index, row in enumerate(observations):
        center, sigma = row["Q2_s2"] / 1e-27, row["sigma_s2"] / 1e-27
        color = "#777777" if index == 0 else "#9C4B94"
        year = "2014" if index == 0 else "2026"
        label = f"Cassini {year}: ({center:g} ± {sigma:g}) × 10⁻²⁷ с⁻²; полоса ±3σ"
        ax.axhspan(center - 3 * sigma, center + 3 * sigma, color=color,
                   alpha=0.10 if index == 0 else 0.17, label=label, zorder=0)
        if index == 0:
            ax.axhspan(center - 3 * sigma, center + 3 * sigma, facecolor="none",
                       edgecolor="#b4b4b4", hatch="///", linewidth=0.6, zorder=0)
        ax.axhline(center, color=color, linewidth=0.85, alpha=0.65, zorder=1)


def _model_curves(ax, results):
    scan = results["field_scan"]
    ax.plot([row["g_external_m_s2"] / 1e-10 for row in scan],
            [row["Q2_s2"] / 1e-27 for row in scan], color="#176A82",
            linewidth=2.5, label="Полная T + QUMOND", zorder=3)
    disk_scan = results.get("disk_field_scan", [])
    if disk_scan:
        density = results["disk_surface_density_msun_pc2"]
        ax.plot([row["g_external_m_s2"] / 1e-10 for row in disk_scan],
                [row["Q2_s2"] / 1e-27 for row in disk_scan], color="#B56B26",
                linewidth=2.1, linestyle=":", zorder=3,
                label=f"Поправка тонкого диска, Σ = {density:g} M☉/пк²")
    nominal = results["nominal"]
    ax.scatter(nominal["g_external_m_s2"] / 1e-10, nominal["Q2_s2"] / 1e-27,
               color="#176A82", edgecolor="white", s=65, linewidth=1, zorder=4)


def _field_limits(ax, results):
    low, high = results["field_ranges"]["physical"]
    for value in (low, high):
        ax.axvline(value / 1e-10, color="#52646E", linewidth=1,
                   linestyle=(0, (4, 4)), alpha=0.65, zorder=1)
    ax.text((low + high) / 2e-10, 0.97, "Основной диапазон галактического поля",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=9, color="#52646E")
    stress_range = results["field_ranges"]["gaia_3sigma_stress"]
    ax.set_xlim(stress_range[0] / 1e-10, stress_range[1] / 1e-10)


def _format_axes(ax, results):
    prediction = results["nominal"]["Q2_s2"] / 1e-27
    scan = results["field_scan"] + results.get("disk_field_scan", [])
    upper = max(row["Q2_s2"] / 1e-27 for row in scan)
    ax.set_ylim(-8, max(upper * 1.19, 20))
    ax.set_xlabel(r"Галактическое ускорение $g_{\rm ext}$, $10^{-10}$ м/с²", labelpad=10)
    ax.set_ylabel(r"Квадруполь $Q_2$, $10^{-27}$ с$^{-2}$", labelpad=10)
    ax.grid(axis="y", color="#e3e8eb", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A8B2B8")
    ax.tick_params(colors="#35444D", length=4)
    field = results["nominal"]["g_external_m_s2"] / 1e-10
    ax.annotate(f"{prediction:.2f}", xy=(field, prediction), xytext=(8, 10),
                textcoords="offset points", color="#176A82", fontsize=10)


def _figure_text(fig, ax, results):
    scale = results["calibration"]["full_t"]["scale_m_s2"] / 1e-10
    fig.suptitle("Внешнее поле Галактики: полная T-форма в QUMOND",
                 x=0.11, y=0.97, ha="left", fontsize=15, fontweight="semibold")
    fig.text(0.11, 0.918, f"a₀ = {scale:.4f} × 10⁻¹⁰ м/с² — фиксированная подгонка по SPARC",
             color="#52646E", fontsize=10)
    handles, labels = ax.get_legend_handles_labels()
    order = list(range(2, len(handles))) + [0, 1]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper left", bbox_to_anchor=(-0.008, -0.22), frameon=False,
              fontsize=9.4, handlelength=3.2, labelspacing=0.8)
    fig.text(0.11, 0.035,
             "Условный тест выбранной T-формы и QUMOND; полосы Cassini показаны отдельно.\n"
             "Погрешности измерения Cassini не включают неопределённость калибровки SPARC.",
             fontsize=9, color="#52646E", linespacing=1.5)


def save_figure(results, output_dir):
    """Save the field scan and separate Cassini intervals as PNG and PDF."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
             "figure.facecolor": "white", "axes.facecolor": "white"}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(10.5, 7.3))
        fig.subplots_adjust(left=0.11, right=0.97, top=0.865, bottom=0.34)
        _observation_bands(ax, results["observations"])
        _model_curves(ax, results)
        _field_limits(ax, results)
        _format_axes(ax, results)
        _figure_text(fig, ax, results)
        for extension in ("png", "pdf"):
            fig.savefig(output_dir / f"qumond_efe_comparison.{extension}", dpi=220)
        plt.close(fig)
