"""Plot saved angular refinement separately from physical admissibility."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_response_check.config import CRITERIA, OUTPUT


def read_case(name):
    stem = OUTPUT / ("analytic_coupling_" + name)
    report = json.loads(stem.with_suffix(".json").read_text())
    values = np.genfromtxt(stem.with_suffix(".csv"), names=True, delimiter=",")
    amplitude = np.hypot(values["S_real"], values["S_imag"])
    saved = report["diagnostics"]["whole_domain"]["max_density_fraction"]
    if not report["linear_system_converged"] or not np.isclose(amplitude.max(), saved, rtol=1e-10):
        raise ValueError("Saved algebraic solution and profile disagree: " + name)
    return {"name": name, "report": report, "radius": values["radius_physical_kpc"], "amplitude": amplitude}


def read_series():
    summary = json.loads((OUTPUT / "analytic_coupling_convergence.json").read_text())
    cases = [read_case(name) for name in summary["cases"]]
    if len({case["report"]["source_sha256"] for case in cases}) != 1:
        raise ValueError("Angular comparison mixes different source files")
    if any(case["report"]["stellar_m2_strength"] != .05 for case in cases):
        raise ValueError("This figure describes the formal stellar strength 0.05 series")
    return summary, cases


def density_curves(axis, cases):
    colors = ["#4477aa", "#228833", "#888888", "#111111", "#cc3311"]
    axis.axvspan(2., 4.5, color="#ddebf7", alpha=.55, label="Selected radii: 2–4.5 kpc")
    for case, color in zip(cases, colors):
        grid = case["report"]["gravity_settings"]
        label = f'L={grid["max_degree"]}, Nθ={grid["angular_count"]}'
        axis.plot(case["radius"], case["amplitude"], color=color, lw=1.7,
                  ls="--" if case["name"] == "l768" else "-", label=label)
    axis.axhline(1., color="#aa2211", ls=":", lw=1.3)
    axis.axhline(CRITERIA["max_density_fraction"], color="#666666", ls=":", lw=1.3)
    axis.text(11.75, 1.02, "Density positivity limit", ha="right", color="#aa2211", fontsize=9)
    axis.text(11.75, .32, "Chosen small-response limit", ha="right", color="#555555", fontsize=9)
    axis.set(xlim=(.5, 12.), ylim=(0., 1.65), xlabel="Physical radius R [kpc]", ylabel="Density harmonic amplitude |S|",
             title="Formal response at stellar strength 0.05")
    axis.legend(loc="upper right", bbox_to_anchor=(1., .57), fontsize=9, framealpha=.92)
    axis.grid(alpha=.18)


def density_annotation(axis, case):
    maximum = case["amplitude"].max()
    selected = (case["radius"] >= 2.) & (case["radius"] <= 4.5)
    local = case["amplitude"][selected].max()
    lines = (f"L=768: max |S| = {maximum:.6f}; minimum Σ/Σ₀ = {1-maximum:.6f}",
             f"Selected radii: max |S| = {local:.6f} > {CRITERIA['max_density_fraction']:.1f}",
             "Negative density somewhere in the annulus; this is not a physical gas model.")
    axis.text(.03, .97, "\n".join(lines), transform=axis.transAxes, va="top", fontsize=9,
              bbox={"facecolor": "white", "edgecolor": "#dddddd", "alpha": .95})


def change_axes(axis, degree, target):
    axis.axhline(target, color="#aa2211", lw=1.2, ls=":", label=f"Chosen target: {target:g}")
    axis.set_xticks(degree)
    axis.set_xlabel("Refined harmonic degree L (Nθ also increases)")
    axis.grid(alpha=.18, which="both")
    axis.legend(fontsize=8, loc="upper right", framealpha=.95)


def velocity_changes(axis, summary):
    degree = [int(pair["to"][1:]) for pair in summary["pairs"]]
    for mode, color in (("U", "#4477aa"), ("V", "#228833")):
        values = [pair["selected"]["max_complex_amplitude_change"][mode] for pair in summary["pairs"]]
        axis.semilogy(degree, values, "o-", color=color, label=f"Δ{mode}, selected 2–4.5 kpc")
    whole = [max(pair["whole"]["max_complex_amplitude_change"][mode] for mode in ("U", "V"))
             for pair in summary["pairs"]]
    axis.semilogy(degree, whole, "s--", color="#888888", label="max(ΔU, ΔV), whole annulus")
    axis.set(title="Change between consecutive angular grids", ylabel="Max complex velocity-amplitude change [km/s]")
    change_axes(axis, degree, summary["targets"]["velocity_amplitude_change_kms"])


def density_changes(axis, summary):
    degree = [int(pair["to"][1:]) for pair in summary["pairs"]]
    for domain, color, marker in (("selected", "#4477aa", "o-"), ("whole", "#888888", "s--")):
        values = [pair[domain]["density_change_over_refined_peak"] for pair in summary["pairs"]]
        axis.semilogy(degree, values, marker, color=color, label=domain.capitalize() + " radii")
    axis.set(ylabel="max |ΔS| / max |S| on refined grid", ylim=(5e-6, 2.))
    change_axes(axis, degree, summary["targets"]["density_change_over_refined_peak"])
    final = summary["pairs"][-1]["selected"]["density_change_over_refined_peak"]
    axis.text(.03, .08, f"512 → 768: {final:.2e} (selected)", transform=axis.transAxes, fontsize=9)


def make_figure(summary, cases):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "font.family": "DejaVu Sans"})
    figure = plt.figure(figsize=(15., 8.1), facecolor="white")
    grid = figure.add_gridspec(2, 2, width_ratios=(1.3, 1.), left=.065, right=.98, bottom=.13, top=.84,
                               wspace=.28, hspace=.43)
    density = figure.add_subplot(grid[:, 0])
    density_curves(density, cases)
    density_annotation(density, cases[-1])
    velocity_changes(figure.add_subplot(grid[0, 1]), summary)
    density_changes(figure.add_subplot(grid[1, 1]), summary)
    figure.suptitle("NGC 2403: angular convergence does not establish physical admissibility", y=.965, fontsize=16)
    figure.text(.5, .91, "All five algebraic systems pass their residual check. L=512 and 768 agree; strength 0.05 remains invalid.",
                 ha="center", fontsize=11)
    figure.text(.5, .04, "Fixed radial gravity grid: 1801; source grid and radial refinement are separate checks.\n"
                 "Finite-annulus linear response, not a nonlinear gas solution or an observational gravity exclusion.",
                 ha="center", fontsize=10, color="#444444")
    return figure


def run():
    summary, cases = read_series()
    figure = make_figure(summary, cases)
    path = OUTPUT / "angular_convergence.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    print(path)


if __name__ == "__main__":
    run()
