"""Integrity and implementation audit for the gas-height evolution stage."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.height_fields import PROJECTION
from ngc2403_evolution_check.provenance import implementation_hashes
from ngc2403_evolution_check.refinement_summary import load_pair, load_cases
from ngc2403_evolution_check.refinement_validation import code_audit, code_record, guarded
from ngc2403_evolution_check.run import PATTERNS
from ngc2403_gravity_response import load_source

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = {"height_receiver_controls": (("validation", "all_pass"), "code_sha256_at_start"),
            "height_gravity_controls": (("passes_requested_controls",), "code_sha256_start"),
            "height_background_controls": (("all_pass",), "code_sha256_start"),
            "height_narrow_controls": (("passes_requested_controls",), "code_sha256_start"),
            "vertical_balance_diagnostic": (("passes_requested_numerical_controls",), "code_sha256_start")}


def read(name):
    return json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes_current(saved):
    return all(digest(ROOT/name) == expected for name, expected in saved.items())


def checked_arrays(name, expected):
    path = OUTPUT/(name+".npz")
    if digest(path) != expected:
        raise ValueError(name+": saved array digest differs")
    with np.load(path) as stored:
        arrays = {key: stored[key] for key in stored.files}
    if any(not np.all(np.isfinite(value)) for value in arrays.values()):
        raise ValueError(name+": nonfinite saved arrays")
    return arrays


def control_source(record):
    if "source_sha256" not in record:
        return {"scope": "Manufactured fields independent of the galaxy source"}
    source = load_source()
    keys = ("source_sha256", "metadata_sha256")
    if any(record[key] != source[key] for key in keys):
        raise ValueError("Control used a different source or physical metadata")
    return {key: source[key] for key in keys}


def control_record(name):
    record = read(name)
    path, start = CONTROLS[name]
    passed = record
    for key in path:
        passed = passed[key]
    if passed is not True or not record["implementation_unchanged_during_run"]:
        raise ValueError(name+": scientific controls did not pass")
    if record[start] != record["code_sha256_at_save"] or not source_hashes_current(record[start]):
        raise ValueError(name+": implementation changed")
    arrays = checked_arrays(name, record["arrays_sha256"])
    return {"json_sha256": digest(OUTPUT/(name+".json")), "arrays_sha256": record["arrays_sha256"],
            "finite_array_count": len(arrays), "declared_controls_pass": True, "source": control_source(record),
            "scope": "Only the declared control directions and norms are checked; no full operator-norm or physical validation."}


def background_agreement(kernel):
    report = read("height_background_controls")
    arrays = checked_arrays("height_background_controls", report["arrays_sha256"])
    radius, values = kernel["arrays"]["radius"], kernel["arrays"]
    source = arrays["candidate__field__radius"]
    force = CubicSpline(source, arrays["candidate__field__force0"])
    expected = {"force0": force(radius), "force0_prime": force(radius, 1),
                "star_phi": CubicSpline(source, arrays["candidate__field__star_phi"])(radius)}
    errors = {key: float(np.max(abs(values[key]-value))/max(np.max(abs(value)), 1e-30)) for key, value in expected.items()}
    if max(errors.values()) > 1e-9:
        raise ValueError("Kernel background differs from the independent same-height calculation")
    return errors


def evolution_records(pair):
    records = {}
    for pattern in PATTERNS:
        cases = load_cases(pair, pattern)
        records[pattern] = {key: case["metadata"] for key, case in zip(("coarse", "fine"), cases)}
    return records


def kernel_records(pairs):
    kernels = {item["name"]: item for pair in pairs for item in (pair["coarse"], pair["fine"])}
    current = implementation_hashes()
    records = {}
    for name, item in kernels.items():
        report = item["report"]
        if report["code_sha256_at_save"] != current or report["projection"]["kind"] != PROJECTION:
            raise ValueError(name+": current projection/runtime identity differs")
        records[name] = {"arrays_sha256": report["arrays_sha256"], "projection": report["projection"],
                         "independent_background_relative_difference": background_agreement(item)}
    return records


def stage_inputs():
    names = ["kernel_n"+str(n)+"_outer12p0_height" for n in (129, 257, 513)]
    pairs = [load_pair(names[index], names[index+1]) for index in range(2)]
    return {"kernels": kernel_records(pairs),
            "pairs": {"_".join(str(len(pair[key]["arrays"]["radius"])) for key in ("coarse", "fine")):
                      evolution_records(pair) for pair in pairs}}


def stage_code_audit():
    report = code_audit()
    for item in report["files"]:
        item["name"] = "ngc2403_evolution_check/"+item["name"]
    paths = sorted((ROOT/"ngc2403_gravity_response").glob("*.py"))
    report["files"].extend(guarded(path.relative_to(ROOT).as_posix(), lambda path=path: code_record(path)) for path in paths)
    report["passes"] = all(item["passes"] for item in report["files"])
    return report


def run():
    code = stage_code_audit()
    if not code["passes"]:
        raise ValueError("Code structure/compilation audit failed")
    before = implementation_hashes()
    report = {"status": "completed_height_stage_integrity_audit", "created_utc": datetime.now(timezone.utc).isoformat(),
              "code": code, "controls": {name: control_record(name) for name in CONTROLS},
              "stage": stage_inputs(), "physical_hypothesis_validated": False}
    report["passes"] = before == implementation_hashes()
    report["scope"] = "Current height-projected kernels and saved trajectories only. Archived midplane data are separate scientific comparisons; they are never accepted as current evolution inputs. Integrity checks do not replace spatial, temporal, variational-discretization or observational validation."
    (OUTPUT/"height_stage_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"passes": report["passes"], "code_files": len(code["files"]), "controls": list(report["controls"])}), flush=True)
    return report


if __name__ == "__main__":
    run()
