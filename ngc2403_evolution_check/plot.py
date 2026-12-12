"""Plot fine-grid artificial controls with explicit spatial-resolution limits."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.convergence import compare_region, horizon_record, load_evolution
from ngc2403_evolution_check.dynamics import equilibrium
from ngc2403_evolution_check.run import PATTERNS

COLORS = {"static": "#222222", "tw_sensitivity": "#009e73", "offset_sensitivity": "#d55e00"}
REGIONS = {"whole_domain": [.5, 12.], "selected_region": [2., 4.5]}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(nodes, name):
    path = OUTPUT/(f"evolution_n{nodes}_outer12p0_"+name)
    report = read_json(path.with_suffix(".json"))
    with np.load(path.with_suffix(".npz")) as archive:
        arrays = {key: archive[key] for key in archive.files}
    settings = report["settings"]
    if settings["stellar_strength"] != .005 or settings["ramp_myr"] != 50. or settings["nodes"] != nodes:
        raise ValueError("Figure requires the declared strength0.005, ramp50, node-count control")
    if "time_step_refinement" not in report or arrays["time_myr"][-1] != 300.:
        raise ValueError("Wait for the completed evolution and time-refinement record")
    return {"report": report, "arrays": arrays}


def case_comparisons(name, report):
    first, second = load_evolution(129, name), load_evolution(257, name)
    output = {}
    for region, bounds in REGIONS.items():
        comparison = compare_region(first, second, bounds)
        actual, saved = horizon_record(comparison, 300.), report["comparisons"][name][region][-1]
        if not all(np.isclose(actual["maximum_difference"][key], saved["maximum_difference"][key], rtol=1e-10, atol=1e-13) for key in ("U", "V", "S")):
            raise ValueError("Spatial report does not match the plotted states: "+name)
        output[region] = comparison
    return output


def load_inputs():
    report = read_json(OUTPUT/"spatial_convergence.json")
    cases = {name: read_run(257, name) for name in PATTERNS}
    if len({case["report"]["source_sha256"] for case in cases.values()}) != 1:
        raise ValueError("Pattern scenarios must use the same source")
    comparisons = {name: case_comparisons(name, report) for name in PATTERNS}
    return cases, comparisons, report


def density_panel(axis, cases):
    for name, case in cases.items():
        arrays = case["arrays"]
        axis.plot(arrays["time_myr"], arrays["max_density_fraction"], color=COLORS[name], lw=1.8,
                  label=f'Ωp={case["report"]["pattern_kms_kpc"]:.2f} km/s/kpc')
    axis.axvspan(0., 50., color="gray", alpha=.12)
    axis.text(.03, .95, "Stellar forcing ramps up over 50 Myr", transform=axis.transAxes, va="top", fontsize=9)
    axis.set(xlim=(0., 300.), xlabel="Time [Myr]", ylabel="Maximum |S| over 0.5–12 kpc")
    axis.set_title("A  Fine-grid density histories (257 radial nodes)", loc="left")
    axis.legend(loc="lower right", fontsize=9)
    axis.grid(alpha=.16)


def cumulative_error(comparison, density):
    errors = comparison["difference"]
    if density:
        peak = np.maximum.accumulate(comparison["peak"]["S"])
        return np.maximum.accumulate(errors["S"])/np.maximum(peak, 1e-30)
    return np.maximum.accumulate(np.maximum(errors["U"], errors["V"]))


def spatial_panel(axis, comparisons, density):
    for name, regions in comparisons.items():
        for region, comparison in regions.items():
            errors = cumulative_error(comparison, density)
            axis.semilogy(comparison["time"][1:], np.maximum(errors[1:], 1e-14), color=COLORS[name],
                          ls="-" if region == "whole_domain" else "--", lw=1.5)
    axis.axhline(.02, color="#a52a2a", ls=":", lw=1.4)
    title = "B  Density resolution error: 129 → 257" if density else "C  Velocity resolution error: 129 → 257"
    ylabel = "max≤t |ΔS| / max≤t |S257|" if density else "max≤t (|ΔU|, |ΔV|) [km/s]"
    axis.set(xlim=(0., 300.), xlabel="Time horizon [Myr]", ylabel=ylabel)
    axis.set_title(title, loc="left")
    axis.text(.30, .04, "Solid: whole annulus; dashed: selected 2–4.5 kpc\nDotted: chosen 2% target" if density else
              "Solid: whole annulus; dashed: selected 2–4.5 kpc\nDotted: chosen 0.02 km/s target", transform=axis.transAxes, va="bottom", fontsize=9,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
    axis.grid(alpha=.16, which="both")


def corotation_radius(bracket, radius, omega, pattern):
    left, right = np.interp(bracket, radius, omega)
    return bracket[0]+(pattern-left)*(bracket[1]-bracket[0])/(right-left)


def corotation_panel(axis, cases):
    settings = cases["static"]["report"]["settings"]
    with np.load(OUTPUT/"kernel_n257_outer12p0.npz") as archive:
        kernel = {key: archive[key] for key in archive.files}
    bg, radius = equilibrium(kernel, settings), kernel["radius"]
    axis.plot(radius, bg["omega"], color=COLORS["static"], label="Pressure-supported gas Ω(R)", lw=2)
    for name in ("tw_sensitivity", "offset_sensitivity"):
        report, color = cases[name]["report"], COLORS[name]
        pattern = report["pattern_kms_kpc"]
        axis.axhline(pattern, color=color, label=f"Scenario Ωp={pattern:.2f}")
        for bracket in report["corotation_brackets_kpc"]:
            center = corotation_radius(bracket, radius, bg["omega"], pattern)
            axis.vlines(center, 0., pattern, color=color, ls=":")
            axis.annotate(f"CR ≈ {center:.2f} kpc", (center, pattern), xytext=(8, 8), textcoords="offset points", fontsize=9, color=color)
    axis.set(xlim=(.5, 12.), ylim=(0., 65.), xlabel="Physical radius R [kpc]", ylabel="Frequency [km/s/kpc]")
    axis.set_title("D  Finite-time equations remain regular at corotation", loc="left")
    axis.legend(loc="upper right", fontsize=8.5)
    axis.grid(alpha=.16)


def final_status(report):
    counts = {region: sum(report["comparisons"][name][region][-1]["passes_weak_control_target"] for name in PATTERNS)
              for region in REGIONS}
    passed = all(count == len(PATTERNS) for count in counts.values())
    line = f'300 Myr spatial targets: whole annulus {counts["whole_domain"]}/3 pass; selected radii {counts["selected_region"]}/3 pass.'
    return line, "#333333" if passed else "#a52a2a"


def make_figure(cases, comparisons, report):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "font.family": "DejaVu Sans"})
    figure, axes = plt.subplots(2, 2, figsize=(14.5, 9.7))
    figure.subplots_adjust(left=.075, right=.98, top=.84, bottom=.15, hspace=.43, wspace=.25)
    density_panel(axes[0, 0], cases)
    spatial_panel(axes[0, 1], comparisons, True)
    spatial_panel(axes[1, 0], comparisons, False)
    corotation_panel(axes[1, 1], cases)
    figure.suptitle("NGC 2403: linear transients and their spatial-resolution limits", y=.96, fontsize=16)
    figure.text(.5, .91, "Artificial stellar strength 0.005; initially zero response; 50 Myr ramp; imposed reflecting S=0 edges at 0.5 and 12 kpc.",
                 ha="center", fontsize=10)
    status, color = final_status(report)
    figure.text(.5, .075, status, ha="center", fontsize=12, color=color)
    figure.text(.5, .035, "Passing small-amplitude or time-step checks does not establish spatial convergence.\n"
                 "These conditional linear controls do not identify the observed stellar pattern or establish a nonlinear galaxy solution.",
                 ha="center", fontsize=10, color="#444444")
    return figure


def run():
    cases, comparisons, report = load_inputs()
    figure = make_figure(cases, comparisons, report)
    path = OUTPUT/"evolution_diagnostics.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    print(path)


if __name__ == "__main__":
    run()
