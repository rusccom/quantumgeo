"""Audit saved refinement artifacts and source constraints without evolving them."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.cowling_boundary import code_hashes as boundary_code_hashes
from ngc2403_evolution_check.dynamics import SCHEME, equilibrium
from ngc2403_evolution_check.provenance import implementation_hashes
from ngc2403_evolution_check.quadrature_summary import read_json, validate_kernel_record
from ngc2403_evolution_check.refinement_audit_artifacts import (
    COWLING_NODES, HORIZONS, artifact_record, cowling_audit, cowling_entries, cowling_header,
    cowling_shared, file_digest, finite_json, read_arrays, require, zero_gravity_case, zero_gravity_kernels)
from ngc2403_evolution_check.refinement_summary import load_cases, load_pair
from ngc2403_evolution_check.run import PATTERNS

FOLDER = Path(__file__).parent
FULL_NODES = (129, 257, 513)
BOUNDARY_PAIRS = ((1025, 1047, 22), (2049, 2093, 44))
BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.Match)
COMPREHENSIONS = (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)


def nesting(node, depth=0):
    depth += int(isinstance(node, BLOCKS))
    depth += len(node.generators) if isinstance(node, COMPREHENSIONS) else 0
    return max([depth]+[nesting(child, depth) for child in ast.iter_child_nodes(node)])


def function_record(node):
    args = node.args
    count = len(args.posonlyargs)+len(args.args)+len(args.kwonlyargs)+int(args.vararg is not None)+int(args.kwarg is not None)
    lines, depth = node.end_lineno-node.lineno+1, nesting(node)
    return {"name": getattr(node, "name", "<lambda>"), "line": node.lineno, "parameters": count, "lines": lines, "nesting": depth,
            "passes": count <= 5 and lines <= 20 and depth <= 3}


def code_record(path):
    raw = path.read_bytes()
    source = raw.decode("utf-8-sig")
    tree = ast.parse(source, filename=str(path))
    compile(tree, str(path), "exec")
    functions = [function_record(node) for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))]
    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    lines = len(source.splitlines())
    return {"file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "ast_and_compile_pass": True,
            "lines": lines, "classes": classes, "functions": functions,
            "passes": lines <= 300 and len(classes) <= 1 and all(row["passes"] for row in functions)}


def guarded(name, operation):
    try:
        result = operation()
        return {"name": name, "passes": result.get("passes", True), "record": result}
    except Exception as error:
        return {"name": name, "passes": False, "error_type": type(error).__name__, "error": str(error)}


def code_audit():
    rows = [guarded(path.name, lambda path=path: code_record(path)) for path in sorted(FOLDER.glob("*.py"))]
    return {"passes": all(row["passes"] for row in rows), "files": rows,
            "counting": "Physical file/function lines, all declared parameters including varargs, and AST control blocks plus every comprehension generator. Definitions add no nesting level. At most one top-level class per file. compile runs only in memory; no pyc or test files."}


def full_case_records(pair, pattern):
    records = {}
    for case in load_cases(pair, pattern):
        require(finite_json(case["metadata"]), case["name"]+": nonfinite metadata")
        record = artifact_record(case["name"], case["metadata"])
        records[case["name"]] = record | {"canonical_operator_checked": True, "metadata": case["metadata"]}
    return records


def full_audit():
    names = ["kernel_n"+str(n)+"_outer12p0_refined" for n in FULL_NODES]
    pairs = [load_pair(names[i], names[i+1]) for i in range(2)]
    kernels = {pair[key]["name"]: pair[key] for pair in pairs for key in ("coarse", "fine")}
    records, cases = {}, {}
    for name, item in kernels.items():
        require(finite_json(item["report"]), name+": nonfinite metadata")
        validate_kernel_record(name, item["arrays"], item["report"], True)
        require(item["report"]["code_sha256_at_save"] == implementation_hashes(), name+": runtime dependency hashes changed")
        records[name] = artifact_record(name, item["report"])
    for pair in pairs:
        for pattern in PATTERNS:
            cases.update(full_case_records(pair, pattern))
    require(len(cases) == 9, "Expected nine distinct full-gravity trajectories")
    return {"kernels": records, "trajectories": cases, "nested_restrictions": [pair["identity"] for pair in pairs],
            "scope": "Existing strict load_pair/load_cases validate exact nested backgrounds, gravity transfer, source, settings, NPZ links, finite arrays, all horizons and canonical fluid operator. No evolution is repeated."}


def boundary_entries():
    entries = [("cowling_boundary_n"+str(n)+"_"+p, n, p, .25) for n in (1047, 2093) for p in PATTERNS]
    return entries+[("cowling_boundary_n2093_"+p+"_halfstep", 2093, p, .125) for p in PATTERNS]


def boundary_header(parent):
    report = read_json("cowling_boundary")
    require(finite_json(report), "Cowling BC summary contains nonfinite values")
    require(report["status"] == "completed_Cowling_boundary_control", "Cowling BC calculation is incomplete")
    require(report["model"] == "Cowling_boundary_sensitivity" and report["fluid_scheme"] == SCHEME, "Cowling BC model/scheme mismatch")
    require(report["code_sha256_start"] == report["code_sha256_current"] == boundary_code_hashes(), "Cowling BC code hashes changed")
    require(report["implementation_unchanged_during_run"], "Cowling BC implementation changed during calculation")
    require(report["source_experiment"] == {"file": "cowling_refinement.json", "sha256": file_digest(OUTPUT/"cowling_refinement.json")}, "Cowling BC parent report changed")
    require(report["shared_background"] == parent["shared_background"], "Cowling BC shared source/background changed")
    require(report["settings"] == parent["settings"] | {"inner_kpc": .2529296875}, "Cowling BC settings differ beyond the inner boundary")
    require(report["grid_pairs"] == [list(row) for row in BOUNDARY_PAIRS] and report["horizons_myr"] == list(HORIZONS), "Cowling BC grids/horizons mismatch")
    require(set(report["cases"]) == {row[0] for row in boundary_entries()}, "Cowling BC case list mismatch")
    require(report["gravity_recomputed"] is False, "Cowling BC must reuse its parent gravity")
    return report


def boundary_common(report, parent, kernels):
    for old, new, offset in BOUNDARY_PAIRS:
        name = "cowling_refinement_kernel_n"+str(old)
        previous = read_arrays(name, parent["kernels"][str(old)]["arrays_sha256"])
        require(all(np.array_equal(value, kernels[new][key][offset:]) for key, value in previous.items() if key != "kernel"), "Cowling BC shared physical samples differ")
        background = equilibrium(kernels[new], report["kernels"][str(new)]["settings"])
        for pattern in PATTERNS:
            row = report["common_grid_checks"][pattern+"_n"+str(new)]
            require(all(value == 0 for value in row["physical_samples_max_difference_global_common"].values()), "Stored common physical check failed")
            require(all(value == 0 for value in row["discrete_forcing_max_difference_selected"].values()), "Stored selected forcing check failed")
            require(row["minimum_omega_squared"] == float(np.min(background["omega"]**2)), "Cowling BC omega check differs")
            require(row["minimum_kappa_squared"] == float(np.min(background["kappa2"])), "Cowling BC kappa check differs")
            case = "cowling_refinement_n"+str(old)+"_"+pattern
            require(report["old_inputs"][case] == parent["cases"][case] == read_json(case), "Cowling BC old trajectory identity differs")


def boundary_horizons(report):
    expected, regions = {str(int(value)) for value in HORIZONS}, {"whole_extended_domain", "selected_region"}
    for pattern in PATTERNS:
        for kind in ("spatial_comparisons", "temporal_comparisons"):
            rows = report[kind][pattern]
            require(set(rows) == expected and all(set(row) == regions for row in rows.values()), "Cowling BC numerical horizons/regions differ")
        rows = report["boundary_sensitivity"][pattern]
        require(set(rows) == expected, "Cowling BC sensitivity horizons differ")
        for row in rows.values():
            require("passes_weak_control_target" not in row and "target" not in row, "Boundary difference must not be a numerical-error gate")
            require(set(row["local_numerical_controls"]) == {"old_spatial", "old_temporal", "new_spatial", "new_temporal"}, "Cowling BC local controls differ")
            require(row["local_controls_pass"] == all(row["local_numerical_controls"].values()), "Cowling BC local-control flag differs")


def boundary_audit():
    parent = cowling_header()
    report = boundary_header(parent)
    shared, background = cowling_shared(parent)
    kernels, records = zero_gravity_kernels(report, background, "cowling_boundary", (1047, 2093))
    cases = {entry[0]: zero_gravity_case(entry, report, kernels[entry[1]]) for entry in boundary_entries()}
    boundary_common(report, parent, kernels)
    boundary_horizons(report)
    return {"summary_sha256": file_digest(OUTPUT/"cowling_boundary.json"), "parent": report["source_experiment"],
            "shared_background": shared, "kernels": records, "trajectories": cases, "case_count": len(cases),
            "scope": "Mandatory separate BC artifact audit: zero J, exact shared physical samples, unchanged source/parent, production canonical operator and all saved horizons. Boundary-condition differences are not interpreted as numerical-error or galaxy-validation gates."}


def projection_audit():
    report = read_json("physics_projection_audit")
    require(finite_json(report), "Projection audit contains nonfinite JSON values")
    require(report["status"] == "read_only_physics_projection_audit" and report["runtime_changed"] is False, "Projection audit scope changed")
    require(report["physical_hypothesis_validated"] is False, "Projection artifact must not claim physical validation")
    for row in report["code_mapping"]:
        path = Path(row["file"])
        require(file_digest(path) == row["file_sha256"], "Projection code mapping SHA changed: "+str(path))
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        require(any(isinstance(node, ast.FunctionDef) and node.name == row["function"] and node.lineno == row["line"] for node in ast.walk(tree)), "Projection function locator differs")
    return {"file": "physics_projection_audit.json", "sha256": file_digest(OUTPUT/"physics_projection_audit.json"),
            "checked_mapping_entries": len(report["code_mapping"]), "mathematical_proof_verified_by_manifest": False,
            "scope": "JSON integrity and current source-file/function mapping only; this check does not prove the physics statements or validate a projected solver."}


def newtonian_artifact():
    report = read_json("Newtonian_projection_control")
    require(finite_json(report), "Newtonian projection report contains nonfinite values")
    require(report["status"] == "completed_Newtonian_height_projection_control", "Newtonian control is incomplete")
    checks = report["validation"]["checks"]
    require(len(checks) == 8 and all(value is True for value in checks.values()) and report["validation"]["all_pass"] is True, "Stored Newtonian controls did not all pass")
    require(report["physical_hypothesis_validated"] is False and report["GQUMOND_runtime_changed"] is False, "Newtonian illustration scope changed")
    current = file_digest(FOLDER/"newtonian_projection_control.py")
    require(report["source_code_sha256"] == current, "Newtonian control source snapshot changed")
    require(report["csv_sha256"] == file_digest(OUTPUT/"Newtonian_projection_control.csv"), "Newtonian control CSV changed")
    binding = report["source_code_sha256_at_start"] is not None and report["source_code_sha256_at_start"] == current
    require(report["execution_binding_established"] == binding, "Newtonian execution-binding flag is inconsistent")
    return {"file": "Newtonian_projection_control.json", "sha256": file_digest(OUTPUT/"Newtonian_projection_control.json"),
            "source_code_sha256": current, "csv_sha256": report["csv_sha256"], "stored_checks_pass": len(checks),
            "execution_binding_established": binding, "capture_scope": report["capture_scope"], "quadratures_repeated": False,
            "scope": "Artifact, current producer-source snapshot and stored control-flag audit only. The original calculation's execution binding is not invented, and this homogeneous Newtonian illustration is not a GQUMOND or galaxy validation."}


def required_paths():
    kernels = ["kernel_n"+str(n)+"_outer12p0_refined" for n in FULL_NODES]
    cases = [name.replace("kernel", "evolution")+"_"+p+"_sbp42" for name in kernels for p in PATTERNS]
    names = kernels+cases+["cowling_refinement_kernel_n"+str(n) for n in COWLING_NODES]+[row[0] for row in cowling_entries()]
    names += ["cowling_boundary_kernel_n"+str(n) for n in (1047, 2093)]+[row[0] for row in boundary_entries()]
    return [OUTPUT/(name+extension) for name in names for extension in (".json", ".npz")]+[
        OUTPUT/"cowling_refinement.json", OUTPUT/"cowling_refinement_shared_background.npz",
        OUTPUT/"cowling_boundary.json", OUTPUT/"physics_projection_audit.json",
        OUTPUT/"Newtonian_projection_control.json", OUTPUT/"Newtonian_projection_control.csv"]


def snapshot(paths):
    return {str(path): file_digest(path) for path in paths}


def run():
    paths = required_paths()
    require(all(path.is_file() and path.stat().st_size > 0 for path in paths), "Wait for all refined and Cowling artifacts before this audit")
    code_paths = sorted(FOLDER.glob("*.py"))+[Path(row["file"]) for row in read_json("physics_projection_audit")["code_mapping"]]
    before = snapshot(paths+code_paths)
    checks = {"source_code": guarded("source_code", code_audit), "full_gravity": guarded("full_gravity", full_audit),
              "cowling": guarded("cowling", cowling_audit), "cowling_boundary": guarded("cowling_boundary", boundary_audit),
              "projection_artifact": guarded("projection_artifact", projection_audit),
              "newtonian_artifact": guarded("newtonian_artifact", newtonian_artifact)}
    stable = before == snapshot(paths+code_paths) and set(FOLDER.glob("*.py")) == set(path for path in code_paths if path.parent == FOLDER)
    passed = stable and all(row["passes"] for row in checks.values())
    report = {"status": "passed_saved_artifact_audit" if passed else "failed_saved_artifact_audit", "passes": passed,
              "created_utc": datetime.now(timezone.utc).isoformat(), "checks": checks, "artifacts_and_code_unchanged_during_audit": stable,
              "input_sha256": before, "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
              "numerical_convergence_certified": False, "physical_hypothesis_validated": False,
              "scope": "Integrity, provenance, code-rule and reproducibility audit of saved results. Existing spatial/temporal errors and their scientific acceptance are not replaced by this manifest. No dynamics or gravity field is recomputed."}
    (OUTPUT/"refinement_validation_manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print({"passes": passed, "groups": {key: value["passes"] for key, value in checks.items()}}, flush=True)
    return report


if __name__ == "__main__":
    run()
