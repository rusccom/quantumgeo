"""Refresh only angular heldout diagnostics, preserving full-data spectral fits."""
import json
import time

import numpy as np

from ngc2403_bisymmetric_check.beam_projection import prepare
from ngc2403_bisymmetric_check.beam_validation import centroid_cv
from ngc2403_bisymmetric_check.inputs import OUTPUT, context, scope
from ngc2403_bisymmetric_check.model import knot_vector, nodes
from ngc2403_bisymmetric_check.reporting import compact_summary, write_json
from ngc2403_bisymmetric_check.scan import blocked_cv


def refresh_flexibility(result, data):
    for count, record in result["sensitivity"]["profile_flexibility"]["records"].items():
        operator = (nodes(data), knot_vector(data["radius"], int(count)))
        record["blocked_cv"] = blocked_cv(data, operator, (5., 10.))


def run():
    started = time.perf_counter()
    data = context()
    result = json.loads((OUTPUT / "results.json").read_text())
    beam = json.loads((OUTPUT / "beam_results.json").read_text())
    knots = np.asarray(result["point"]["free_circular"]["radial_knots"])
    result["scope"] = scope()
    result["blocked_cv"] = blocked_cv(data, (nodes(data), knots))
    refresh_flexibility(result, data)
    prepared = prepare(data)
    beam["centroid_blocked_cv"] = centroid_cv(data, (prepared["stamps"], knots), result["blocked_cv"])
    result["heldout_refresh_seconds"] = time.perf_counter() - started
    write_json("results.json", result)
    write_json("beam_results.json", beam)
    write_json("beam_checkpoint.json", beam)
    write_json("summary.json", compact_summary(result, beam))
    print(json.dumps(compact_summary(result, beam), indent=2), flush=True)


if __name__ == "__main__":
    run()
