"""Run the fixed-mask NGC2403 beam/channel experiment without changing old data."""
import csv
import hashlib
import json

import numpy as np

from gqumond_disk_check.run import save_json
from ngc2403_forward_check.emission import beam_stencil, latent_images
from ngc2403_forward_check.experiment import run_controls, run_scenarios
from ngc2403_forward_check.geometry import control_geometries
from ngc2403_forward_check.inputs import MOMENT, OUTPUT, ROOT, load_context
from ngc2403_forward_check.plot import make_plot
from ngc2403_forward_check.scope import SCOPE


def fingerprints():
    paths = [MOMENT, ROOT / "gqumond_disk_check/results/nuisance_fit.json",
             ROOT / "gqumond_kinematics_check/results/spectral_profile_check.npz",
             ROOT / "ngc2403_baryon_check/results/curves.npz"]
    output = {}
    for path in paths:
        with path.open("rb") as stream:
            output[str(path.relative_to(ROOT))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return output


def outcome(scenarios):
    baseline = scenarios["nominal"]["rings"]
    fine = scenarios["half_pixel_quadrature"]["rings"]
    difference = max(abs(a["model_c1_kms"] - b["model_c1_kms"]) for a, b in zip(baseline, fine))
    control = max(abs(row["model_minus_observed_kms"]) for row in scenarios["empirical_control"]["rings"])
    return {"half_pixel_max_ring_difference_kms": difference,
            "quadrature_pass": difference < SCOPE["criteria"]["max_quadrature_ring_difference_kms"],
            "control_max_ring_residual_kms": control,
            "control_pass": control < SCOPE["criteria"]["max_control_ring_residual_kms"],
            "gravity_identified": False,
            "decision": "evaluate_angular_predictions_and_kinematic_identifiability",
            "sign_change_survives_all_fixed_theory_scenarios": all(scenarios[key]["residual_changes_sign"] for key in scenarios if key != "empirical_control")}


def save_tables(result, arrays, context):
    rows = [{"scenario": key, **row} for key, value in result["scenarios"].items() for row in value["rings"]]
    with (OUTPUT / "ring_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUTPUT / "spectra.npz", **arrays, axis_kms=context["axis"],
                        sample_indices=context["indices"], observed_gaussian_kms=context["observed"])
    save_json(OUTPUT / "results.json", result)
    make_plot(result, OUTPUT / "comparison.png")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    context = load_context()
    latent = latent_images(context["region"])
    scenarios, arrays = run_scenarios(context, latent)
    controls, control_arrays = run_controls(context, latent)
    scenarios.update(controls)
    arrays.update(control_arrays)
    result = {"scope": SCOPE, "samples": len(context["indices"]),
              "beam": beam_stencil(context["region"]["header"])["beam"],
              "brightness_reconvolution_relative_rms": {key: value["relative_image_rms"] for key, value in latent.items()},
              "input_sha256": fingerprints(), "scenarios": scenarios, "outcome": outcome(scenarios),
              "empirical_geometry_sensitivity": control_geometries(context, latent)}
    save_tables(result, arrays, context)
    print(json.dumps(result["outcome"], indent=2), flush=True)


if __name__ == "__main__":
    main()
