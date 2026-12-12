"""Run the reproducible conditional harmonic and blocked prediction experiment."""
import csv
import json
from pathlib import Path

import numpy as np

from gqumond_disk_check.run import save_json
from ngc2403_forward_check.emission import emission_stamps, latent_images
from ngc2403_forward_check.inputs import load_context
from ngc2403_forward_check.run import fingerprints
from ngc2403_flow_check.basis import build_problem, specifications
from ngc2403_flow_check.diagnostics import degeneracy_diagnostic
from ngc2403_flow_check.experiment import bound_sensitivity, cross_validate, in_sample
from ngc2403_flow_check.plot import make_plot
from ngc2403_flow_check.quadrature import spatial_check
from ngc2403_flow_check.scope import SCOPE

OUTPUT = Path(__file__).parent / "results"


def run_models(context, problem):
    records, arrays = {}, {}
    for name, spec in specifications().items():
        record, arrays[name + "_in_sample_kms"] = in_sample(context, problem, spec)
        record["cross_validation"] = {}
        for offset in (0, 2):
            cv, arrays[name + "_heldout_offset" + str(offset) + "_kms"] = cross_validate(context, problem, spec, offset)
            record["cross_validation"][str(offset)] = cv
        records[name] = record
        print(json.dumps({"model": name, "in_sample_rms": record["gaussian"]["weighted_los_rms_kms"],
                          "heldout_rms": [item["gaussian"]["weighted_los_rms_kms"] for item in record["cross_validation"].values()]}), flush=True)
        save_json(OUTPUT / "partial_results.json", records)
    return records, arrays


def comparison_rows(models):
    rows = []
    for name, result in models.items():
        rows.append({"model": name, "partition": "in_sample", **{key: result["gaussian"][key]
                     for key in ("weighted_los_rms_kms", "max_abs_ring_c1_residual_kms", "max_gaussian_minus_centroid_kms")}})
        for offset, item in result["cross_validation"].items():
            rows.append({"model": name, "partition": "heldout_offset" + offset, **{key: item["gaussian"][key]
                         for key in ("weighted_los_rms_kms", "max_abs_ring_c1_residual_kms", "max_gaussian_minus_centroid_kms")}})
    return rows


def summary(result):
    models = result["models"]
    baseline = models["fixed_circular"]["gaussian"]["weighted_los_rms_kms"]
    gains = {name: {"in_sample_rms_reduction_kms": baseline - models[name]["gaussian"]["weighted_los_rms_kms"],
                   "heldout_rms_reduction_kms": [baseline - cv["gaussian"]["weighted_los_rms_kms"]
                                                 for cv in models[name]["cross_validation"].values()]}
             for name in ("fixed_harmonic", "harmonic_control")}
    return {"sample_count": result["sample_count"], "velocity_comparison": comparison_rows(models),
            "high_order_gain_relative_to_fixed_circular": gains, "gravity_identified": False,
            "spatial_quadrature": result["spatial_quadrature"], "structural_degeneracy": result["structural_degeneracy"],
            "interpretation": "Kinematic freedom does not identify gravity; the zero-additional-intrinsic-c1 ansatz is restricted. Heldout predictions are conditional on the shared brightness model."}


def save_result(context, result, arrays):
    save_json(OUTPUT / "results.json", result)
    rows = comparison_rows(result["models"])
    save_json(OUTPUT / "summary.json", summary(result))
    with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUTPUT / "predictions.npz", **arrays, sample_indices=context["indices"],
                        observed_gaussian_kms=context["observed"])
    make_plot(result, OUTPUT / "comparison.png")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    context = load_context()
    latent = latent_images(context["region"], (30,))[30]
    problem = build_problem(context, emission_stamps(context, latent["image"]))
    models, arrays = run_models(context, problem)
    result = {"scope": SCOPE, "sample_count": len(context["indices"]), "input_sha256": fingerprints(),
              "models": models, "structural_degeneracy": degeneracy_diagnostic(context, problem),
              "spatial_quadrature": spatial_check(context, latent["image"], models, arrays),
              "bound_sensitivity_centroid_only": bound_sensitivity(context, problem, specifications())}
    save_result(context, result, arrays)


if __name__ == "__main__":
    main()
