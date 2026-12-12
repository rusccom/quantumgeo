"""Source-to-response figure; artificial weak controls remain explicitly labelled."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).parent / "results"
SOURCE = OUTPUT.parents[1] / "ngc2403_source_check" / "results" / "source_profiles.csv"
COLORS = {"full": "#b84343", "weak": "#2377b5"}
STYLES = {"full": "--", "weak": "-"}


def read_table(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def read_potential(name):
    with np.load(OUTPUT / (name + "_potential.npz")) as saved:
        return {key: saved[key].copy() for key in saved.files}


def read_inputs():
    names = {"full": "full_primary", "weak": "strength_0p05"}
    data = {"summary": json.loads((OUTPUT / "response_summary.json").read_text(encoding="utf-8")),
            "source": read_table(SOURCE),
            "response": {key: read_table(OUTPUT / (name + ".csv")) for key, name in names.items()},
            "potential": {"full": read_potential("full"), "weak": read_potential("strength_0p05")}}
    verify_inputs(data)
    return data


def complex_column(table, name):
    return table[name + "_real"] + 1j * table[name + "_imag"]


def verify_table(table, report):
    actual = float(np.max(abs(complex_column(table, "S"))))
    expected = report["whole_domain"]["max_density_fraction"]
    if not np.isclose(actual, expected, rtol=1e-8, atol=1e-9):
        raise RuntimeError("Response CSV and completed summary refer to different calculations")


def verify_inputs(data):
    summary = data["summary"]
    if "gravity_grid" not in summary or summary["gravity_grid"]["max_degree"] < 192:
        raise RuntimeError("Wait for the completed fine-gravity response summary")
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != summary["source_sha256"]:
        raise RuntimeError("The source and response summary hashes differ")
    full = summary["full_source"]["cases"]["primary"]
    verify_table(data["response"]["full"], full)
    verify_table(data["response"]["weak"], summary["strength_controls"]["strength_0p05"]["fluid"])
    if full["valid_linear_response"] or full["whole_domain"]["positive_density"]:
        raise RuntimeError("The saved result no longer supports this figure's invalid-density label")
    if any(len(field["radius_kpc"]) != summary["gravity_grid"]["radial_count"] for field in data["potential"].values()):
        raise RuntimeError("Potential arrays and fine-gravity summary use different radial grids")


def paired_line(axis, radius, values, name):
    labels = {"full": "Full imaging source", "weak": "Artificial 0.05 x stellar m2"}
    axis.plot(radius, values, STYLES[name], color=COLORS[name], lw=1.55, label=labels[name])


def format_axis(axis, title, ylabel, selected=False):
    axis.set(title=title, xlabel="Physical radius [kpc]", ylabel=ylabel)
    axis.set_xlim((2., 4.5) if selected else (.5, 12.))
    axis.set_ylim(bottom=0)
    axis.axvspan(2., 4.5, color="#dce6e9", alpha=.65, zorder=0)
    axis.grid(alpha=.22, linewidth=.65)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=9)


def source_panel(axis, data):
    source = data["source"]
    mode = source["star_surface2_real_msun_pc2"] + 1j * source["star_surface2_imag_msun_pc2"]
    ratio = abs(mode) / source["star_surface0_msun_pc2"]
    for name, strength in (("full", 1.), ("weak", .05)):
        paired_line(axis, source["radius_kpc"], strength * ratio, name)
    format_axis(axis, "a  Stellar source", r"$|\Sigma_{\star,2}|/\Sigma_{\star,0}$")
    axis.text(.98, .95, "Imaging shape; prescribed radial mass", ha="right", va="top",
              transform=axis.transAxes, fontsize=8)


def force_panel(axis, data):
    for name, field in data["potential"].items():
        radius = field["radius_kpc"]
        force = np.hypot(abs(field["dphi2_kms2_kpc"]), 2 * abs(field["phi2_kms2"]) / radius)
        keep = (radius >= .5) & (radius <= 12.)
        paired_line(axis, radius[keep], force[keep] / abs(field["g0_kms2_kpc"][keep]), name)
    format_axis(axis, "b  Potential response", r"$\sqrt{|\Phi_2'|^2+|2\Phi_2/R|^2}/|g_0|$")
    axis.text(.98, .95, "Complex force-amplitude norm", ha="right", va="top",
              transform=axis.transAxes, fontsize=8)


def response_panel(axis, data, mode, title):
    for name, table in data["response"].items():
        paired_line(axis, table["radius_physical_kpc"], abs(complex_column(table, mode)), name)
    label = r"$|S|=|\Sigma_{g,2}|/\Sigma_{g,0}$" if mode == "S" else "$|" + mode + "|$ [km/s]"
    format_axis(axis, title, label)


def density_panel(axis, data):
    response_panel(axis, data, "S", "c  Gas density response")
    limit = data["summary"]["criteria"]["max_density_fraction"]
    axis.axhline(limit, color="#666666", ls=":", lw=1.1, label=f"Small-response gate {limit:g}")
    axis.axhline(1., color="#b84343", ls=":", lw=1.1, label="Negative density possible above 1")
    maximum = abs(complex_column(data["response"]["full"], "S")).max()
    axis.text(.98, .96, f"Full source INVALID: sampled max = {maximum:.2f}",
              ha="right", va="top", transform=axis.transAxes, fontsize=8, color=COLORS["full"])
    axis.legend(loc="upper right", bbox_to_anchor=(1., .84), fontsize=7.5, framealpha=.9)


def boundary_difference(reference, variant, radius):
    differences = []
    for mode in ("U", "V"):
        first = np.interp(radius, reference["radius_physical_kpc"], complex_column(reference, mode))
        second = np.interp(radius, variant["radius_physical_kpc"], complex_column(variant, mode))
        differences.append(abs(second - first))
    return np.maximum(*differences)


def boundary_label(name, summary):
    labels = {"velocity_edges": "U = 0 edges", "expanded_domain": "Expanded 0.35-16 kpc",
              "contracted_domain": "Contracted 0.7-10 kpc"}
    nonlinear = summary["weak_boundary_controls"][name]["fluid"]["nonlinear_equations"]
    remainder = nonlinear["max_continuity_remainder_over_omega"]
    limit = summary["criteria"]["max_nonlinear_continuity_fraction"]
    suffix = f"\nINVALID: continuity {remainder:.3f} > {limit:g}" if remainder > limit else ""
    return labels[name] + suffix


def boundary_panel(axis, data):
    radius = np.linspace(2., 4.5, 1001)
    for name, color in (("velocity_edges", "#45698a"), ("expanded_domain", "#c68b32"),
                        ("contracted_domain", "#9a4d9c")):
        variant = read_table(OUTPUT / ("weak_" + name + ".csv"))
        verify_table(variant, data["summary"]["weak_boundary_controls"][name]["fluid"])
        difference = boundary_difference(data["response"]["weak"], variant, radius)
        axis.plot(radius, difference, color=color, lw=1.3, label=boundary_label(name, data["summary"]))
    limit = data["summary"]["criteria"]["max_boundary_velocity_change_kms"]
    axis.axhline(limit, color="#333333", ls="--", lw=1.1, label=f"Chosen gate {limit:g} km/s")
    format_axis(axis, "f  Weak control: boundary dependence", r"$\max(|\Delta U|,|\Delta V|)$ [km/s]", True)
    axis.legend(fontsize=7.2, loc="upper right", framealpha=.9)
    axis.text(.02, .96, "Complex amplitudes; not LOS errors", va="top",
              transform=axis.transAxes, fontsize=7.5)


def main():
    data = read_inputs()
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold"})
    figure, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    source_panel(axes[0, 0], data)
    force_panel(axes[0, 1], data)
    density_panel(axes[0, 2], data)
    response_panel(axes[1, 0], data, "U", "d  Radial velocity response")
    response_panel(axes[1, 1], data, "V", "e  Tangential velocity response")
    boundary_panel(axes[1, 2], data)
    figure.suptitle("NGC2403: imaging source → GQUMOND potential → isothermal gas response", y=.975, fontsize=16)
    figure.text(.5, .937, "Gas perturbation gravity frozen: full source invalid   |   0.05 x stellar m2: artificial control, not a fit", ha="center", fontsize=11)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .922), ncol=2, frameon=False)
    figure.text(.5, .025, "Shading: selected 2-4.5 kpc. Primary annulus: 0.5-12 kpc, S = 0 at edges.\nCowling responses; boundary sensitivities are controls, not confidence intervals. No observational gravity verdict.", ha="center", fontsize=9)
    figure.subplots_adjust(left=.065, right=.985, bottom=.12, top=.84, hspace=.36, wspace=.3)
    figure.savefig(OUTPUT / "response_diagnostics.png", dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
