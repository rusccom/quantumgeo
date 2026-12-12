"""Run the finite-step and bounded-refinement diagnostic without altering old fits."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import gc
import time
import numpy as np

from gqumond_optimizer_check.calculation import coordinate_slices, refine, verify_candidates
from gqumond_optimizer_check.inputs import local_banks, local_bounds, saved_input, scope, settings
from gqumond_optimizer_check.knot_diagnostic import run as knot_check
from gqumond_optimizer_check.reporting import save_json, save_slices, summary


def original_stopping(reference):
    keys = ("success", "message", "optimality", "objective", "data_chi2", "prior_chi2", "nfev")
    return {key: reference[key] for key in keys} | {"requested_gtol": 1e-4,
        "meaning": "xtol success indicates a sufficiently small trust-region step; the gradient stopping criterion was not met. Objective stored by the old optimizer used interpolated QUMOND, while saved data_chi2 used direct GQUMOND."}


def coarse_pass(reference, grid):
    started = time.perf_counter()
    banks = local_banks(reference, grid)
    build_seconds = time.perf_counter() - started
    initial = np.asarray(reference["values"])
    slices = coordinate_slices(initial, banks, (1e-4, .01))
    candidate = refine(initial, banks, local_bounds(initial), 15)
    return slices, candidate | {"bank_build_seconds": build_seconds}


def nominal_pass(reference, coarse, grid):
    banks = local_banks(reference, grid)
    initial = np.asarray(reference["values"])
    slices = coordinate_slices(initial, banks, (.001,))
    start = np.asarray(coarse["values"])
    candidate = refine(start, banks, local_bounds(initial), 8)
    verification = verify_candidates(reference, coarse, candidate, banks)
    return slices, candidate, verification


def main():
    reference, grid = saved_input(), settings()
    result = {"scope": scope(), "source_sha256": reference["sha256"],
              "settings": grid, "original_stopping": original_stopping(reference)}
    slices, coarse = coarse_pass(reference, grid["coarse"])
    result.update({"slices": {"coarse": slices}, "coarse_refinement": coarse})
    save_json("checkpoint.json", result)
    gc.collect()
    slices, nominal, verification = nominal_pass(reference, coarse, grid["nominal"])
    result["slices"]["nominal"] = slices
    result.update({"nominal_refinement": nominal, "direct_verification": verification})
    result["knot_diagnostic"] = knot_check(grid["nominal"])
    save_json("knot_diagnostic.json", result["knot_diagnostic"])
    save_json("results.json", result)
    save_json("summary.json", summary(result))
    save_slices(result)
    print({"direct_improvement": verification["direct_improvement"], "best": verification["best_direct_label"]}, flush=True)


if __name__ == "__main__":
    main()
