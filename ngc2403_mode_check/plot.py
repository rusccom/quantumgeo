"""Conditional stationary response, feedback amplification and corotation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_mode_check.config import OUTPUT

RESPONSE = Path(__file__).resolve().parents[1]/"ngc2403_response_check/results"
COLORS = {"baseline": "#222222", "expanded_primary": "#0072b2", "contracted_bvp": "#009e73",
          "pattern3_primary": "#cc79a7", "pattern6_primary": "#d55e00"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def baseline():
    values = np.genfromtxt(RESPONSE/"resolved_weak_control.csv", delimiter=",", names=True)
    report = read_json(RESPONSE/"resolved_coupling.json")
    return {"radius": values["radius_physical_kpc"], "S": values["S_real"]+1j*values["S_imag"],
            "source_sha256": report["source_sha256"], "strength": report["weak_stellar_m2_strength"]}


def profiles():
    cases = {"baseline": baseline()}
    for name in ("expanded_primary", "contracted_bvp", "pattern3_primary", "pattern6_primary"):
        saved = np.load(OUTPUT/(name+".npz"))
        report = read_json(OUTPUT/(name+".json"))
        if not report["linear_system_converged"]:
            raise ValueError("Unverified algebraic solve: "+name)
        cases[name] = {"radius": saved["radius"], "S": saved["S"], "source_sha256": report["source_sha256"],
                       "strength": report["stellar_m2_strength"]}
    if len({value["source_sha256"] for value in cases.values()}) != 1:
        raise ValueError("Sensitivity plots must use the same source")
    if any(value["strength"] != .005 for value in cases.values()):
        raise ValueError("This figure describes the artificial strength0.005 control")
    return cases


def selected_curve(axis, case, name, label):
    axis.plot(case["radius"], abs(case["S"]), color=COLORS[name], label=label, lw=1.8)
    axis.set(xlim=(2., 4.5), ylim=(0., .065), xlabel="Physical radius R [kpc]", ylabel="Gas density harmonic |S|")
    axis.grid(alpha=.16)


def boundary_panel(axis, cases):
    labels = {"baseline": "Edges 0.50–12 kpc", "expanded_primary": "Edges 0.35–16 kpc",
              "contracted_bvp": "Edges 0.70–10 kpc"}
    for name, label in labels.items():
        selected_curve(axis, cases[name], name, label)
    axis.set_title("A  Moving imposed S=0 boundaries; Ωp=0", loc="left")
    axis.legend(loc="upper right", fontsize=9)


def pattern_panel(axis, cases):
    labels = {"baseline": "Ωp = 0", "pattern3_primary": "Ωp = 3", "pattern6_primary": "Ωp = 6"}
    for name, label in labels.items():
        selected_curve(axis, cases[name], name, label+" km/s/kpc")
    axis.set_title("B  Numerical pattern controls; same 0.50–12 kpc edges", loc="left")
    axis.legend(loc="upper right", fontsize=9)


def observed_scenarios(report):
    rows = report["corotation_model_check"]["cases"]
    wanted = (("Fathi_conditional_geometry_scaled", "Fathi 2009 scenario", "#009e73"),
              ("Tamburro_distance_only_scaled", "Tamburro 2008 scenario", "#d55e00"))
    output = []
    for key, label, color in wanted:
        row = next(item for item in rows if item["label"] == key)
        output.append({"label": label, "color": color, "pattern": row["omega_kms_kpc"],
                       "radius": row["Rcr_kpc_by_sound"]["10.0"][0]})
    return output


def frequency_panel(axis, report):
    values = np.genfromtxt(OUTPUT/"local_stability_profiles.csv", delimiter=",", names=True)
    axis.plot(values["radius_kpc"], values["Omega_kms_kpc"], color="#222222", label="Gas Ω(R)", lw=2)
    axis.plot(values["radius_kpc"], values["kappa_kms_kpc"]/2, color="#666666", ls="--", label="κ(R)/2", lw=1.6)
    for row in observed_scenarios(report):
        axis.axhline(row["pattern"], color=row["color"], lw=1.5, label=f'{row["label"]}: {row["pattern"]:.2f}')
        axis.vlines(row["radius"], 0, row["pattern"], color=row["color"], ls=":")
        axis.plot(row["radius"], row["pattern"], "o", color=row["color"])
        axis.annotate(f'CR {row["radius"]:.2f} kpc', (row["radius"], row["pattern"]),
                      xytext=(8, 9), textcoords="offset points", color=row["color"], fontsize=9)
    axis.set(xlim=(.5, 12.), ylim=(0., 65.), xlabel="Physical radius R [kpc]", ylabel="Frequency [km/s/kpc]")
    axis.set_title("C  Literature-scaled scenarios cross gas corotation", loc="left")
    axis.legend(loc="upper right", fontsize=8.5)
    axis.grid(alpha=.16)


def feedback_panel(axis, report):
    mode = report["ritz_modes_nearest_one"][0]
    value = mode["eigenvalue_K"]["real"]
    gain = report["forced_response"]["weighted_response_over_forcing"]
    bound = report["restricted_singular_diagnostic"]["inverse_norm_lower_bound_if_invertible"]
    axis.set_axis_off()
    axis.set_title("D  Stationary feedback K=LJ at Ωp=0", loc="left")
    axis.text(.02, .82, f"Closest verified Ritz value: {value:.6f}", fontsize=16, transform=axis.transAxes)
    axis.text(.02, .69, f"Distance to 1: {mode['distance_to_one']:.4f}    |    Direct residual: {mode['direct_relative_residual']:.1e}",
              fontsize=10, transform=axis.transAxes)
    axis.text(.02, .48, f"Weighted forced gain       {gain:.2f}×", fontsize=16, transform=axis.transAxes)
    axis.text(.02, .34, f"Inverse-norm lower bound   ≥ {bound:.1f}", fontsize=14, transform=axis.transAxes)
    axis.text(.02, .19, "Bound assumes invertibility; not a full condition number.\nRitz residual is not an eigenvalue-error bound for a nonnormal operator.",
              fontsize=9, color="#555555", transform=axis.transAxes)
    axis.text(.02, .02, "Near-neutral stationary feedback ≠ temporal instability", fontsize=11,
              color="#a52a2a", transform=axis.transAxes)


def make_figure(cases, modes, observations):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "font.family": "DejaVu Sans"})
    figure, axes = plt.subplots(2, 2, figsize=(14.6, 9.4))
    figure.subplots_adjust(left=.07, right=.98, bottom=.14, top=.84, hspace=.43, wspace=.23)
    boundary_panel(axes[0, 0], cases)
    pattern_panel(axes[0, 1], cases)
    frequency_panel(axes[1, 0], observations)
    feedback_panel(axes[1, 1], modes)
    figure.suptitle("NGC 2403: conditional response depends on boundaries and pattern speed", fontsize=16, y=.96)
    figure.text(.5, .91, "Top panels: the same selected radii and artificial stellar strength 0.005; imposed S=0 edges are not measured gas boundaries.",
                 ha="center", fontsize=10)
    figure.text(.5, .065, "Literature speeds are method- and geometry-dependent scenarios, not an identified speed of the measured IRAC stellar m=2.\n"
                 "Angular checks are reported separately; radial/source-grid checks remain case-dependent. No nonlinear galaxy model is established.",
                 ha="center", fontsize=10, color="#444444")
    return figure


def run():
    cases = profiles()
    modes = read_json(OUTPUT/"stationary_omega0_arnoldi60.json")
    observations = read_json(OUTPUT/"observational_constraints.json")
    if modes["source_sha256"] != cases["baseline"]["source_sha256"]:
        raise ValueError("Feedback and response use different source files")
    figure = make_figure(cases, modes, observations)
    path = OUTPUT/"mode_diagnostics.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    print(path)


if __name__ == "__main__":
    run()
