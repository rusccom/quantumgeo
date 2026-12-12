"""Run with python -m ngc2403_vertical_check.run from the workspace root."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import hashlib
import json
import time
from pathlib import Path

from ngc2403_forward_check.emission import latent_images
from ngc2403_vertical_check.config import SCOPE, scenarios
from ngc2403_vertical_check.experiment import beam_runs, convergence, exact_thin_check, point_scan, selected_scenarios
from ngc2403_vertical_check.inputs import ROOT, load_inputs
from ngc2403_vertical_check.report import compact, figure, save_arrays, save_json, save_table
from ngc2403_vertical_check.support import emission_support


def fingerprints():
    paths = [ROOT / "ngc2403_forward_check/results/results.json", ROOT / "gqumond_disk_check/results/nuisance_fit.json",
             ROOT / "gqumond_kinematics_check/results/spectral_profile_check.npz"]
    paths += list(Path(__file__).parent.glob("*.py"))
    paths += [ROOT / "gqumond_kinematics_check/data/NGC_2403_NA_CUBE_THINGS.FITS",
              ROOT / "gqumond_disk_check/data/NGC_2403_NA_MOM0_THINGS.FITS"]
    output = {}
    for path in paths:
        with path.open("rb") as stream:
            output[str(path.relative_to(ROOT))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return output


def calculations(context):
    scan = point_scan(context)
    save_json("point_scan.json", scan)
    chosen = selected_scenarios(scan)
    latent = latent_images(context["region"], (30,))[30]
    rows, arrays = beam_runs(context, latent["image"], chosen)
    save_json("full_beam.json", rows)
    result = {"point_scan": scan, "selected_scenarios": chosen, "full_beam": rows,
              "exact_thin_check": exact_thin_check(context, latent["image"], arrays),
              "convergence": convergence(context, latent["image"], rows, arrays),
              "emission_support": emission_support(context, latent["image"], chosen),
              "brightness_relative_reconvolution_rms": latent["relative_image_rms"]}
    return result, arrays


def main():
    start = time.perf_counter()
    context = load_inputs()
    save_json("scope.json", {"scope": SCOPE, "scenarios": scenarios(), "input_sha256": fingerprints()})
    result, arrays = calculations(context)
    result.update({"scope": SCOPE, "samples": len(context["indices"]), "runtime_seconds": time.perf_counter() - start,
                   "input_sha256": fingerprints(), "previous_control_pass": context["prior_control_pass"]})
    save_arrays(context, arrays)
    save_table("point_scan.csv", result["point_scan"])
    save_table("full_beam.csv", result["full_beam"])
    save_json("results.json", result)
    save_json("summary.json", compact(result))
    figure(result["full_beam"])
    print(json.dumps(compact(result), indent=2), flush=True)


if __name__ == "__main__":
    main()
