"""Run the conditional bisymmetric identifiability experiment."""
import time

from ngc2403_bisymmetric_check.diagnostics import algebra_check, rank_check, ring_comparison, ring_summary
from ngc2403_bisymmetric_check.beam_run import forward_check
from ngc2403_bisymmetric_check.fitting import free_circular, residual_metrics
from ngc2403_bisymmetric_check.inputs import context, fixed_parameters, scope, source_hashes
from ngc2403_bisymmetric_check.model import baseline_velocity, knot_vector, nodes
from ngc2403_bisymmetric_check.reporting import compact_summary, write_csv, write_json, write_predictions, write_profiles
from ngc2403_bisymmetric_check.scan import blocked_cv, complete_scan
from ngc2403_bisymmetric_check.sensitivity import sensitivities


def point_fit(data, operator):
    solutions, scan = complete_scan(data, operator)
    free = free_circular(data, operator)
    predictions = {"fixed_circular": baseline_velocity(operator[0], data), "free_circular": free["prediction"]}
    predictions.update({"bisymmetric_cap" + cap: fit["prediction"] for cap, fit in solutions.items()})
    rings = ring_comparison(data, predictions)
    write_csv("phase_scan.csv", scan)
    write_csv("rings.csv", rings)
    write_profiles(solutions, data)
    write_predictions(predictions, data)
    return {"solutions": solutions, "free_circular": free, "rings": ring_summary(rings),
            "metrics": {label: residual_metrics(values, data) for label, values in predictions.items()},
            "algebra": {cap: algebra_check(data, fit) for cap, fit in solutions.items()}}


def run():
    started = time.perf_counter()
    data = context()
    operator = (nodes(data), knot_vector(data["radius"]))
    result = {"scope": scope(), "source_hashes": source_hashes(), "sample_count": len(data["radius"]),
              "geometry": data["theory"], "fixed_parameters": fixed_parameters(), "point": point_fit(data, operator),
              "rank_diagnostics": rank_check(data, operator)}
    write_json("checkpoint.json", result)
    print("Point phase search finished", result["point"]["metrics"], flush=True)
    result["blocked_cv"] = blocked_cv(data, operator)
    result["sensitivity"] = sensitivities(data, operator, result["point"]["solutions"])
    result["beam_result_file"] = "beam_results.json"
    beam = forward_check(data, result["point"], result["blocked_cv"])
    result["elapsed_seconds"] = time.perf_counter() - started
    write_json("results.json", result)
    write_json("summary.json", compact_summary(result, beam))
    print("Heldout RMS", result["blocked_cv"]["aggregate_heldout_weighted_rms_kms"], flush=True)


if __name__ == "__main__":
    run()
