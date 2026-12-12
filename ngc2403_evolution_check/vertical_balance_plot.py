"""Reproducible figure from verified, completed vertical support diagnostics."""
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent/"results"
INPUT = OUTPUT/"vertical_balance_diagnostic.json"
NAME = "vertical_balance_plot"
TITLE = "Local isothermal support required by the fixed gas layer"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def verified_calculation(report):
    if report["status"] != "completed_conditional_vertical_diagnostic" or not report["passes_requested_numerical_controls"]:
        raise ValueError("A completed diagnostic with passed numerical controls is required")
    if not report["implementation_unchanged_during_run"] or report["code_sha256_start"] != report["code_sha256_at_save"]:
        raise ValueError("The calculation changed during execution")
    for name, expected in report["code_sha256_start"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT/name
        if digest(path.read_bytes()) != expected:
            raise ValueError("Calculation code identity mismatch: "+name)


def input_bundle():
    report_bytes, array_bytes = INPUT.read_bytes(), INPUT.with_suffix(".npz").read_bytes()
    report = json.loads(report_bytes)
    verified_calculation(report)
    if digest(array_bytes) != report["arrays_sha256"]:
        raise ValueError("Diagnostic NPZ identity does not match its completed report")
    with np.load(io.BytesIO(array_bytes), allow_pickle=False) as arrays:
        data = {"radius": arrays["radius_kpc"], "height": arrays["height_over_h"],
                "speed_squared": arrays["joint_refined__required_isothermal_speed_squared"]}
    if any(np.any(~np.isfinite(value)) for value in data.values()) or np.any(data["speed_squared"] < 0):
        raise ValueError("Required support must be finite and nonnegative before taking its square root")
    if data["speed_squared"].shape != (len(data["radius"]), len(data["height"])):
        raise ValueError("Support shape does not match the diagnostic coordinates")
    data["speed"] = np.sqrt(data.pop("speed_squared"))
    return report, data, {"report_sha256": digest(report_bytes), "arrays_sha256": digest(array_bytes)}


def height_mask(data):
    return (data["height"] >= .25) & (data["height"] <= 3.)


def reference_line(axis, sound):
    axis.axhline(sound, color="#363b42", lw=1.7, ls="--", label=r"Assumed $c_s=10$ km s$^{-1}$ (conditional)")


def radial_panel(axis, data, sound):
    speed = data["speed"][:, height_mask(data)]
    lower, upper = np.min(speed, axis=1), np.max(speed, axis=1)
    axis.fill_between(data["radius"], lower, upper, color="#39749b", alpha=.23,
                      label=r"Min–max over sampled $0.25\leq z/h_g\leq3$")
    for values in (lower, upper):
        axis.plot(data["radius"], values, "o-", color="#2c5f85", lw=1.6, ms=4)
    reference_line(axis, sound)
    axis.set(title="A   Variation with radius", xlabel=r"Cylindrical radius $R$ (kpc)", xlim=(.25, 12.25), ylim=(3., 32.))
    axis.set_xticks([.5, 2., 4., 6., 8., 10., 12.])
    axis.legend(loc="upper right", fontsize=9, frameon=False)


def profile_index(data, radius):
    indices = np.flatnonzero(np.isclose(data["radius"], radius, atol=1e-12, rtol=0.))
    if len(indices) != 1:
        raise ValueError("Every plotted profile must match exactly one stored radius")
    return int(indices[0])


def height_panel(axis, data, sound):
    mask = height_mask(data)
    for radius, color in ((2., "#c55a11"), (3., "#2364aa"), (4.5, "#2b8a78")):
        values = data["speed"][profile_index(data, radius), mask]
        axis.plot(data["height"][mask], values, "o-", color=color, lw=2., ms=5, label=f"$R={radius:g}$ kpc")
    reference_line(axis, sound)
    axis.set(title="B   Variation with height", xlabel=r"Height above the plane $z/h_g$", xlim=(.15, 3.1), ylim=(8.8, 23.5))
    axis.set_xticks([.25, .5, 1., 2., 3.])
    axis.legend(loc="upper left", ncol=2, fontsize=9, frameon=False)


def style_axes(axes):
    for axis in axes:
        axis.set_ylabel(r"Required local isothermal speed $c_{\rm req}$ (km s$^{-1}$)")
        axis.grid(color="#d9e0e7", lw=.7, alpha=.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)


def figure_labels(figure, report):
    figure.suptitle(TITLE, fontsize=16, weight="bold", y=.96, color="#243746")
    figure.text(.5, .905, "Model diagnostic, not an observed velocity dispersion", ha="center", fontsize=11)
    height = report["gas_height_kpc"]*1000
    formula = r"$c_{\rm req}^{\,2}=h_g\,(\partial\Phi/\partial z)\,/\,[2\tanh(z/h_g)]$"
    figure.text(.075, .135, formula+f"     Fixed gas height: {height:.2f} pc", fontsize=11)
    figure.text(.075, .085, "Envelope shows height variation, not uncertainty. Markers are calculated samples; connecting lines guide the eye.", fontsize=9.5)
    figure.text(.075, .045, "Refined GQ field: radial step 1.25 pc, L=768, 1536 angular nodes. Constant isotropic support is an additional hypothesis.", fontsize=9.5)


def render_figure(report, data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12})
    figure, axes = plt.subplots(1, 2, figsize=(13., 6.3))
    figure.subplots_adjust(left=.075, right=.98, bottom=.25, top=.79, wspace=.21)
    radial_panel(axes[0], data, report["assumed_radial_sound_kms"])
    height_panel(axes[1], data, report["assumed_radial_sound_kms"])
    style_axes(axes)
    figure_labels(figure, report)
    path = OUTPUT/(NAME+".png")
    figure.savefig(path, dpi=180, facecolor="white", metadata={"Title": TITLE, "Software": "Matplotlib "+matplotlib.__version__})
    plt.close(figure)
    return path


def save_record(report, identities, image_path):
    script = Path(__file__).resolve()
    if digest(INPUT.read_bytes()) != identities["report_sha256"] or digest(INPUT.with_suffix(".npz").read_bytes()) != identities["arrays_sha256"]:
        raise ValueError("The diagnostic artifacts changed during figure generation")
    record = {"status": "completed_verified_diagnostic_plot", "title": TITLE, "input_report": INPUT.name,
              "input_arrays": INPUT.with_suffix(".npz").name, **identities, "sha256_verified_before_array_loading": True,
              "plot_script": script.relative_to(ROOT).as_posix(), "plot_script_sha256": digest(script.read_bytes()),
              "png": image_path.name, "png_sha256": digest(image_path.read_bytes()),
              "calculation_code_sha256": report["code_sha256_start"], "axis_source_sha256": report["axis_source_sha256"],
              "software": {"matplotlib": matplotlib.__version__, "numpy": np.__version__},
              "field": "joint_refined", "height_interval": [.25, 3.], "profile_radii_kpc": [2., 3., 4.5],
              "scope": "Required local isothermal support of the imposed gas profile, not observed vertical dispersion. The envelope spans stored heights, not uncertainty. A height-dependent c_req is not a non-isothermal dispersion solution; that requires the pressure-gradient derivative of the dispersion. Constant isotropic support at the radial cs value is only a conditional comparison.",
              "primary_source": report["primary_source"], "numerical_controls": report["joint_local_force_refinement"]}
    (OUTPUT/(NAME+".json")).write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return record


def run():
    report, data, identities = input_bundle()
    path = render_figure(report, data)
    record = save_record(report, identities, path)
    print(path, record["png_sha256"], flush=True)
    return record


if __name__ == "__main__":
    run()
