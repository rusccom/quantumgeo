"""Reviewable JSON, profile arrays and compact physical-bias figures."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_vertical_check.config import OUTPUT


def save_json(name, value):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_table(name, rows):
    columns = ["curve", "scenario", "max_abs_ring_bias_kms", "median_signed_tangential_los_bias_kms",
               "los_residual_rms_kms", "aligned_profile_rms_noise_median", "width_absolute_difference_median_kms",
               "observed_toward_minus_away_median", "model_toward_minus_away_median"]
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)


def save_arrays(context, arrays):
    packed = {label + "/" + key: value for label, values in arrays.items() for key, value in values.items()}
    packed.update({"axis_kms": context["axis"], "sample_indices": context["indices"],
                   "observed_gaussian_kms": context["observed"], "observed_profiles_noise": context["observed_profiles"],
                   "observed_width_kms": context["observed_width"]})
    np.savez_compressed(OUTPUT / "profiles.npz", **packed)


def plot_rows(axis, rows, key, title):
    for row in rows:
        if row["curve"] != "fixed_gravity":
            continue
        radius = [ring["radius_nominal_kpc"] for ring in row["rings"]]
        values = [ring[key] for ring in row["rings"]]
        axis.plot(radius, values, "o-", label=row["scenario"])
    axis.axhline(0, color="black", lw=.7)
    axis.set(xlabel="Nominal radius [kpc]", ylabel="Recovered c1 difference [km/s]", title=title)
    axis.legend(fontsize=7)


def figure(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    plot_rows(axes[0], vertical_increments(rows), "vertical_minus_cold_beam_c1_kms", "Additional vertical bias relative to the same cold beam")
    plot_rows(axes[1], rows, "model_minus_observed_c1_kms", "Fixed gravity: model minus observed Gaussian peak")
    fig.suptitle("NGC2403: positive thin + thick Gaussian layers; conditional emission scenarios")
    fig.savefig(OUTPUT / "vertical_bias.png", dpi=180)
    plt.close(fig)


def vertical_increments(rows):
    baselines = {row["curve"]: row for row in rows if row["scenario"] == "cold_midplane"}
    output = []
    for row in rows:
        baseline = {ring["ring_index"]: ring for ring in baselines[row["curve"]]["rings"]}
        rings = [{"ring_index": ring["ring_index"], "radius_nominal_kpc": ring["radius_nominal_kpc"],
                  "vertical_minus_cold_beam_c1_kms": ring["model_c1_kms"] - baseline[ring["ring_index"]]["model_c1_kms"]}
                 for ring in row["rings"]]
        shifts = [ring["vertical_minus_cold_beam_c1_kms"] for ring in rings]
        output.append({"curve": row["curve"], "scenario": row["scenario"], "rings": rings,
                       "additional_vertical_range_kms": [min(shifts), max(shifts)],
                       "max_abs_additional_vertical_kms": max(map(abs, shifts))})
    return output


def compact(result):
    best = min((row for row in result["full_beam"] if row["curve"] == "empirical_control"), key=lambda row: row["aligned_profile_rms_noise_median"])
    strongest = max((row for row in result["full_beam"] if row["curve"] == "fixed_gravity"), key=lambda row: row["max_abs_ring_bias_kms"])
    return {"samples": result["samples"], "selected_scenarios": result["selected_scenarios"],
            "best_shape_empirical": best, "largest_fixed_gravity_bias": strongest,
            "exact_thin_check": result["exact_thin_check"], "convergence": result["convergence"],
            "emission_support": result["emission_support"],
            "additional_vertical_relative_to_same_thin_beam": vertical_increments(result["full_beam"]),
            "interpretation": result["scope"]["interpretation"]}
