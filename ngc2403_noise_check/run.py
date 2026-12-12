"""Reproduce with python -m ngc2403_noise_check.run from the workspace root."""
import hashlib
import time
from pathlib import Path

import numpy as np

from ngc2403_forward_check.inputs import ROOT, load_context
from ngc2403_noise_check.config import SCOPE
from ngc2403_noise_check.diagnostics import all_models, analytic_sensitivity, monte_carlo_probes, validate_simulation
from ngc2403_noise_check.model import estimate_noise
from ngc2403_noise_check.report import figure, save_arrays, save_json, save_pairs


def fingerprints():
    paths = list(Path(__file__).parent.glob("*.py"))
    paths += [ROOT/"gqumond_kinematics_check/data/NGC_2403_NA_CUBE_THINGS.FITS", ROOT/"gqumond_kinematics_check/results/spectral_profile_check.npz"]
    output = {}
    for path in paths:
        with path.open("rb") as stream:
            output[str(path.relative_to(ROOT))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return output


def result_summary(context, model):
    models = all_models(model)
    return {"scope": SCOPE, "samples": len(context["indices"]), "channels": len(context["axis"]),
            "noise_jy_beam_quantiles": np.quantile(model["noise_jy_beam"], [0, .1, .5, .9, 1]).tolist(),
            "channel_spacing_abs_kms_range": [float(np.min(np.abs(np.diff(context["axis"])))), float(np.max(np.abs(np.diff(context["axis"]))))],
            "models": {name: candidate["diagnostics"] for name, candidate in models.items()},
            "simulation_validation": validate_simulation(context, model),
            "analytic_sensitivity": analytic_sensitivity(context, model), "monte_carlo": monte_carlo_probes(context, model),
            "original_mask50_global_channel_indices": np.flatnonzero(model["original_mask50"].all(axis=0)).tolist()}


def main():
    start = time.perf_counter()
    context = load_context()
    model = estimate_noise(context)
    print("Estimated noise covariance and alternatives", flush=True)
    result = result_summary(context, model)
    result.update({"input_sha256": fingerprints(), "numpy_version": np.__version__, "runtime_seconds": time.perf_counter()-start})
    save_json("results.json", result)
    save_arrays(context, model)
    save_pairs(all_models(model))
    figure(model)
    print({"normalization": result["noise_jy_beam_quantiles"], "covariance": model["diagnostics"]["spatial"],
           "validation_pass": all(row["roundtrip_pass"] for row in result["simulation_validation"]),
           "runtime_seconds": result["runtime_seconds"]}, flush=True)


if __name__ == "__main__":
    main()
