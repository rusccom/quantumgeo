"""Run with python -m gqumond_joint_check.run from the workspace root."""
import gc
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
import platform
import time
import numpy as np
import scipy

from gqumond_joint_check.galaxy import contexts
from gqumond_joint_check.inputs import grids, hashes, inputs, scope
from gqumond_joint_check.reporting import figure, save_json, save_table, summary
from gqumond_joint_check.scan import broad_scan, candidates, refinements
from gqumond_joint_check.validation import solar_checks, validate


def calculate(data, settings):
    state = {"banks": contexts(data["reference"], settings["coarse"]),
             "solar": data["solar"], "prior_chi2": data["reference"]["prior_chi2"]}
    rows = broad_scan(state, data["reference"], lambda values: save_json("scan_checkpoint.json", values))
    refined = refinements(state, rows)
    chosen = candidates(state, data["reference"], refined)
    save_json("coarse_candidates.json", chosen)
    del state
    gc.collect()
    return {"scan": rows, "refinements": refined, "validation": validate(data, chosen, settings),
            "solar_sensitivity": solar_checks(data, chosen)}


def main():
    start = time.perf_counter()
    data, settings = inputs(), grids()
    result = {"scope": scope(), "grids": settings, "fixed_reference": data["reference"], "input_sha256": hashes()}
    save_json("scope.json", result)
    result.update(calculate(data, settings))
    result["runtime"] = {"seconds": time.perf_counter() - start, "python": platform.python_version(),
                         "numpy": np.__version__, "scipy": scipy.__version__}
    save_json("results.json", result)
    save_json("summary.json", summary(result))
    save_table("scan.csv", result["scan"])
    save_table("candidates.csv", result["validation"]["fine"])
    figure(result["scan"], data["reference"])
    print(json.dumps(summary(result), indent=2), flush=True)


if __name__ == "__main__":
    main()
