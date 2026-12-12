"""Scientific figures for the gravity correction and finite-time refinement."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_evolution_check.config import OUTPUT

COLORS = {"static": "#607d8b", "tw_sensitivity": "#1565c0", "offset_sensitivity": "#b45f06"}
LABELS = {"static": "Ωp = 0", "tw_sensitivity": "Ωp = 21,35", "offset_sensitivity": "Ωp = 31,00"}


def read(name):
    return json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))


def basis_panel(axis, key):
    old, refined = read("kernel_basis_validation"), read("local_quadrature")
    name = "n257_column226"
    radius = np.asarray(old["directions"][name]["receiver_radius_kpc"])
    mask = (radius >= 10.2) & (radius <= 11.2)
    for count, color in (("1801", "#c62828"), ("6001", "#78909c")):
        values = np.asarray(old["grids"][count]["profiles"][name][key])
        axis.plot(radius[mask], values[mask], ".-", markersize=3, color=color, label="Лог-сетка, "+count+" узел")
    values = np.asarray(refined["grids"]["0.005"]["profiles"][name][key])
    axis.plot(radius[mask], values[mask], ".-", markersize=3, color="#00695c", label="Локальная сетка, 5 пк", linewidth=2)
    axis.axvline(10.697265625, color="0.7", linewidth=.8, linestyle=":")
    axis.set(xlabel="Радиус, кпк", ylabel="Φ₂, (км/с)²" if key == "phi" else "∂Φ₂/∂R, (км/с)²/кпк")
    axis.set_title("Потенциал узкого источника" if key == "phi" else "Радиальная производная потенциала")
    axis.legend(fontsize=8)
    axis.grid(alpha=.2)


def convergence_panel(axis, region):
    old = read("spatial_convergence")["comparisons"]
    new = read("quadrature_summary")["new_fluid_spatial_comparison"]
    primary = read("sbp42_summary")["new_fluid_spatial_comparison"]
    for name, color in COLORS.items():
        for data, style in ((old, ":"), (new, "--"), (primary, "-")):
            rows = data[name][region]
            times = [row["through_myr"] for row in rows]
            error = [100*row["relative_difference_over_fine_peak"]["S"] for row in rows]
            axis.plot(times, error, style, color=color, label=LABELS[name] if style == "-" else None)
    axis.axhline(2, color="black", linestyle="--", linewidth=1, label="Порог 2%")
    axis.set(xlabel="Горизонт расчёта, млн лет", ylabel="Различие плотности 129→257, %", yscale="log")
    axis.set_title("Всё кольцо: 0,5–12 кпк" if region == "whole_domain" else "Участок: 2–4,5 кпк")
    axis.legend(fontsize=8, ncol=2)
    axis.grid(alpha=.2, which="both")


def main():
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.6), constrained_layout=False)
    basis_panel(axes[0, 0], "phi")
    basis_panel(axes[0, 1], "dphi")
    convergence_panel(axes[1, 0], "whole_domain")
    convergence_panel(axes[1, 1], "selected_region")
    figure.suptitle("Проверка точности гравитации и движения газа", fontsize=15)
    figure.text(.5, .035, "Внизу: точки — прежний расчёт; штрихи — исправлены гравитация и источник; сплошная — также схема газа SBP(4,2).", ha="center", fontsize=9)
    figure.text(.5, .012, "Слабое условное возмущение: 0,5% звёздного источника. Это не проверенный нелинейный прогноз для галактики.", ha="center", fontsize=9, color="#8b1a1a")
    figure.tight_layout(rect=(0, .06, 1, .95))
    figure.savefig(OUTPUT/"quadrature_diagnostics.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
