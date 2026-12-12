"""Run python -m ngc2403_gravity_response.run for the fixed actual source."""
import hashlib
import time
from pathlib import Path

from ngc2403_gravity_response.comparison import compare_results
from ngc2403_gravity_response.config import SCOPE
from ngc2403_gravity_response.consistency import analytic_checks, axisymmetric_check
from ngc2403_gravity_response.experiments import action_cases, grid_cases
from ngc2403_gravity_response.inputs import SOURCE, load_source
from ngc2403_gravity_response.report import figure, save_arrays, save_json, save_profiles


def fingerprints():
    paths = list(Path(__file__).parent.glob("*.py"))+[SOURCE/"source_profiles.csv", SOURCE/"source_metadata.json"]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def frozen_provenance(source):
    result = fingerprints()
    if result[str(SOURCE/"source_profiles.csv")] != source["source_sha256"] or result[str(SOURCE/"source_metadata.json")] != source["metadata_sha256"]:
        raise RuntimeError("Source files changed during the gravity calculation; rerun from a fixed source snapshot")
    return result


def action_comparison(results):
    return {name: {"full_domain": compare_results(results[name], results["primary"]),
                   "local_domain": compare_results(results[name], results["primary"], (2., 4.))}
            for name in ("qumond_ell0", "screened_ell190pc")}


def main():
    start, source = time.perf_counter(), load_source()
    mathematical = {"analytic": analytic_checks(), "axisymmetric": axisymmetric_check(source)}
    results, cases, convergence = grid_cases(source)
    changed, action_records = action_cases(source)
    results.update(changed)
    summary = {"scope": SCOPE, "source_sha256": source["source_sha256"], "input_sha256": frozen_provenance(source),
               "mathematical": mathematical, "cases": cases+action_records, "convergence": convergence,
               "action_comparison": action_comparison(results), "runtime_seconds": time.perf_counter()-start,
               "primary_case": "primary", "source_metadata": source["metadata"]}
    save_json("results.json", summary)
    save_json("exploratory.json", {"source_sha256": source["source_sha256"], "case": cases[0], "status": "Exploratory resolution; use primary for exported inference inputs"})
    save_arrays(results)
    save_profiles(results["primary"])
    save_profiles(results["exploratory"], "potential_profiles_exploratory.csv")
    figure(results["primary"])
    print({"local_refinement_passes": [row["within_local_target"] for row in convergence], "runtime_seconds": summary["runtime_seconds"]}, flush=True)


if __name__ == "__main__":
    main()
