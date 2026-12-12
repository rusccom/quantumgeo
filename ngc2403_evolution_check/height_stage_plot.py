"""Show new spatial gates separately from the archived-to-height model change."""
import hashlib
import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.height_archive import file_digest
from ngc2403_evolution_check.quadrature_summary import read_json
from ngc2403_evolution_check.refinement_plot import (
    plt, read_reports, plot_series, format_error_axis, legend_handles)


def read_inputs():
    report = read_json("height_stage_analysis")
    path = OUTPUT/report["profiles"]["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["profiles"]["sha256"]:
        raise ValueError("Stage profile arrays disagree with the analyzed data")
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    if any(not np.all(np.isfinite(value)) for value in arrays.values()):
        raise ValueError("Stage profiles must be finite")
    paths = [OUTPUT/row["file"] for row in report["height_spatial_refinement"]]
    if any(file_digest(path.stem) != row["sha256"] for path, row in zip(paths, report["height_spatial_refinement"])):
        raise ValueError("Spatial convergence reports changed after stage analysis")
    return report, arrays, read_reports(paths)


def profile_panel(axis, arrays, field, title, ylabel):
    radius = arrays["n513__radius_kpc"]
    for stage, label, style, color in (("midplane", "Archived midplane", "--", "#7C617D"),
                                        ("height", "Finite gas height", "-", "#215E83")):
        axis.plot(radius, arrays["n513__"+stage+"__"+field], label=label, linestyle=style, color=color, linewidth=1.9)
    axis.set(title=title, xlabel="Radius [kpc]", ylabel=ylabel, xlim=(radius[0], radius[-1]))
    axis.grid(alpha=.2)
    axis.legend(frameon=False, fontsize=10)


def figure_labels(figure, report):
    same = all(row["matching_inputs"]["exact_same_gravity_options"] for row in report["nodes"].values())
    height = report["shared_heights_kpc"]["gas_height_kpc"]
    change = "Projection change at the same gravity resolution" if same else "Projection and numerical gravity-resolution change"
    figure.suptitle("NGC 2403: finite-height receiver", fontsize=16, y=.98)
    figure.text(.5, .943, "Top: fluid-grid density gates within the height model. Bottom: model change on 513 nodes.", ha="center", fontsize=11)
    figure.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(.5, .077), ncol=5, frameon=False, fontsize=10)
    figure.text(.5, .052, change+"; fixed sech² gas height "+format(height, ".4f")+" kpc.", ha="center", fontsize=10)
    figure.text(.5, .027, "Lower panels are not convergence gates. Unit stellar forcing precedes the common ramp and strength 0.005; no observational validation.",
                ha="center", fontsize=9, color="#555555")


def make_figure(report, arrays, pairs):
    figure, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    plot_series(axes[0, 0], pairs, "whole_domain", "S")
    plot_series(axes[0, 1], pairs, "selected_region", "S")
    format_error_axis(axes[0, 0], "Height model density: whole annulus", r"Max $|\Delta S|$ / fine-grid peak [%]", 2.)
    format_error_axis(axes[0, 1], "Height model density: selected 2–4.5 kpc", r"Max $|\Delta S|$ / fine-grid peak [%]", 2.)
    profile_panel(axes[1, 0], arrays, "gas_rotation_kms", "Pressure-corrected gas rotation", "Rotation [km/s]")
    profile_panel(axes[1, 1], arrays, "stellar_force_norm", "Unit stellar forcing amplitude", r"$\sqrt{|f_R|^2+|f_\phi|^2}$ [(km/s)$^2$/kpc]")
    figure_labels(figure, report)
    figure.subplots_adjust(left=.075, right=.98, top=.875, bottom=.18, hspace=.40, wspace=.25)
    return figure


def run():
    report, arrays, pairs = read_inputs()
    figure = make_figure(report, arrays, pairs)
    path = OUTPUT/report["figure"]
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
    print(path, flush=True)
    return path


if __name__ == "__main__":
    run()
