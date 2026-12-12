"""Scientific view of matched 129/257/513 fluid refinement reports."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.dynamics import SCHEME
from ngc2403_evolution_check.run import PATTERNS

REPORTS = ("refined129_257_summary.json", "refined257_513_summary.json")
COLORS = {"static": "#2457A7", "tw_sensitivity": "#B24A22", "offset_sensitivity": "#21816B"}
LABELS = {"static": r"$\Omega_p=0$", "tw_sensitivity": r"$\Omega_p=21.35$", "offset_sensitivity": r"$\Omega_p=31.00$"}
STYLES = ("--", "-")


def read_reports(paths):
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    if [row["node_pair"] for row in reports] != [[129, 257], [257, 513]]:
        raise ValueError("This figure requires the consecutive 129/257 and 257/513 comparisons")
    if any(row["primary_scheme"] != SCHEME for row in reports):
        raise ValueError("Reports use a different fluid scheme")
    center = [reports[0]["kernels"]["fine"], reports[1]["kernels"]["coarse"]]
    keys = ("name", "arrays_sha256", "source_sha256", "metadata_sha256", "derived_source_sha256", "gravity", "settings")
    if any(center[0][key] != center[1][key] for key in keys):
        raise ValueError("Consecutive refinement reports must share the exact middle kernel")
    keys = ("name", "arrays_sha256", "fluid_operator_sha256", "settings", "pattern_kms_kpc", "step_myr")
    for pattern in PATTERNS:
        first, second = reports[0]["inputs"][pattern]["fine"], reports[1]["inputs"][pattern]["coarse"]
        if any(first[key] != second[key] for key in keys):
            raise ValueError("Consecutive refinement reports must share the exact middle trajectory")
    return reports


def plot_series(axis, reports, region, component):
    for index, report in enumerate(reports):
        for pattern in PATTERNS:
            rows = report["new_fluid_spatial_comparison"][pattern][region]
            values = [100*row["relative_difference_over_fine_peak"]["S"] if component == "S" else
                      max(row["maximum_difference"]["U"], row["maximum_difference"]["V"]) for row in rows]
            axis.plot([row["through_myr"] for row in rows], values, marker="o", markersize=4,
                      linestyle=STYLES[index], color=COLORS[pattern], linewidth=1.8, alpha=.8 if index == 0 else 1.)


def format_error_axis(axis, title, ylabel, threshold):
    axis.set(title=title, xlabel="Time horizon [Myr]", ylabel=ylabel, xlim=(10, 310))
    axis.axhline(threshold, color="#A32525", linewidth=1.2, zorder=0)
    axis.text(.98, threshold, str(threshold)+("% limit" if threshold == 2. else " km/s limit"),
              transform=axis.get_yaxis_transform(), ha="right", va="bottom", fontsize=9, color="#A32525")
    axis.set_yscale("log")
    axis.grid(alpha=.2, which="both")


def location_panel(axis, reports):
    radii = []
    for index, report in enumerate(reports):
        for pattern in PATTERNS:
            rows = report["exact_shared_node_comparison"][pattern]["whole_domain"]
            positions = [row["maximum_locations"]["S"]["radius_kpc"] for row in rows]
            radii.extend(positions)
            axis.plot([row["through_myr"] for row in rows], positions, marker="o", markersize=4,
                      color=COLORS[pattern], linestyle=STYLES[index], linewidth=1.8)
    inner = reports[-1]["kernels"]["fine"]["settings"]["inner_kpc"]
    axis.axhspan(inner, inner+.5, color="#C5C5C5", alpha=.25)
    axis.set(title="Where the largest shared-node density error occurs", xlabel="Time horizon [Myr]",
             ylabel="Peak-error radius [kpc]", xlim=(10, 310), ylim=(inner-.03, max(max(radii)+.15, inner+.6)))
    axis.text(.02, .97, "Shading: inner 0.5 kpc edge strip", transform=axis.transAxes, va="top", fontsize=9)
    axis.grid(alpha=.2)


def legend_handles():
    patterns = [Line2D([], [], color=COLORS[key], linewidth=2, label=LABELS[key]) for key in PATTERNS]
    pairs = [Line2D([], [], color="#333333", linestyle=style, linewidth=2, label=label)
             for style, label in zip(STYLES, ("129 → 257 nodes", "257 → 513 nodes"))]
    return patterns+pairs


def figure_labels(figure, reports):
    strength = reports[-1]["inputs"]["static"]["fine"]["settings"]["stellar_strength"]
    figure.suptitle("NGC 2403: fluid-grid refinement at fixed gravity and source", fontsize=16, y=.98)
    figure.text(.5, .94, "SBP(4,2) · artificial stellar strength "+str(strength)+" · same pressure boundaries", ha="center", fontsize=11)
    figure.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(.5, .085), ncol=5, frameon=False, fontsize=10)
    figure.text(.5, .055, "Errors are maxima through each horizon; complex fields are compared without phase or amplitude alignment.", ha="center", fontsize=10)
    figure.text(.5, .028, "Shared-node locations use no interpolation. Linear control only; gravity resolution and natural-cubic boundary error remain separate.", ha="center", fontsize=9, color="#555555")


def make_figure(reports):
    figure, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    plot_series(axes[0, 0], reports, "whole_domain", "S")
    plot_series(axes[0, 1], reports, "selected_region", "S")
    plot_series(axes[1, 0], reports, "whole_domain", "velocity")
    format_error_axis(axes[0, 0], "Density: whole annulus", r"Max $|\Delta S|$ / fine-grid peak [%]", 2.)
    format_error_axis(axes[0, 1], "Density: selected 2–4.5 kpc", r"Max $|\Delta S|$ / fine-grid peak [%]", 2.)
    format_error_axis(axes[1, 0], "Velocity: whole annulus", r"Max of $|\Delta U|$, $|\Delta V|$ [km/s]", .02)
    location_panel(axes[1, 1], reports)
    figure_labels(figure, reports)
    figure.subplots_adjust(left=.075, right=.98, top=.875, bottom=.19, hspace=.38, wspace=.25)
    return figure


def run():
    reports = read_reports([OUTPUT/name for name in REPORTS])
    figure = make_figure(reports)
    path = OUTPUT/"refinement_diagnostics.png"
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
    print(path, flush=True)


if __name__ == "__main__":
    run()
