"""Shared artifact and zero-self-gravity checks for the refinement audit."""
import hashlib
from pathlib import Path

import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.cowling_refinement import code_hashes, nested_background_check
from ngc2403_evolution_check.dynamics import SCHEME, kernel_input_digest, validate_operator
from ngc2403_evolution_check.kernel import saved_arrays
from ngc2403_evolution_check.provenance import SOURCE_ARRAYS, source_digest
from ngc2403_evolution_check.quadrature_summary import (
    load_arrays, read_json, validate_evolution_arrays, validate_radius)
from ngc2403_evolution_check.radial_derivative import derivative_matrix, norm_weights
from ngc2403_evolution_check.run import PATTERNS
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source

COWLING_NODES = (129, 257, 513, 1025, 2049)
HORIZONS = (20., 50., 100., 200., 300.)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_arrays(name, expected):
    require(file_digest(OUTPUT/(name+".npz")) == expected, name+": NPZ digest mismatch")
    arrays = load_arrays(name)
    require(all(np.all(np.isfinite(value)) for value in arrays.values()), name+": nonfinite arrays")
    return arrays


def finite_json(value):
    if isinstance(value, dict):
        return all(finite_json(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_json(item) for item in value)
    return bool(np.isfinite(value)) if isinstance(value, float) else True


def bundle(name):
    report = read_json(name)
    require(finite_json(report), name+": nonfinite JSON values")
    return read_arrays(name, report["arrays_sha256"]), report


def artifact_record(name, report):
    return {"name": name, "json_sha256": file_digest(OUTPUT/(name+".json")),
            "arrays_sha256": report["arrays_sha256"], "finite_arrays_checked": True}


def cowling_entries():
    entries = [("cowling_refinement_n"+str(n)+"_"+p, n, p, .25) for n in COWLING_NODES for p in PATTERNS]
    return entries+[("cowling_refinement_n2049_"+p+"_halfstep", 2049, p, .125) for p in PATTERNS]


def cowling_header():
    report = read_json("cowling_refinement")
    require(finite_json(report), "Cowling summary contains nonfinite values")
    require(report["status"] == "completed_Cowling_numerical_control", "Cowling calculation is incomplete")
    require(report["model"] == "Cowling_J_equal_zero" and report["fluid_scheme"] == SCHEME, "Cowling model/scheme mismatch")
    require(report["nodes"] == list(COWLING_NODES) and report["finest_nodes"] == 2049, "Cowling grid list mismatch")
    require(report["horizons_myr"] == list(HORIZONS), "Cowling horizon list mismatch")
    require(report["code_sha256_start"] == report["code_sha256_current"] == code_hashes(), "Cowling code hashes changed")
    require(report["implementation_unchanged_during_run"], "Cowling implementation changed during calculation")
    require(set(report["cases"]) == {row[0] for row in cowling_entries()}, "Cowling case list mismatch")
    return report


def cowling_shared(report):
    record = report["shared_background"]
    require(record["arrays_file"] == "cowling_refinement_shared_background.npz", "Unexpected shared background artifact")
    arrays = read_arrays("cowling_refinement_shared_background", record["arrays_sha256"])
    original = load_source()
    require(all(record[key] == original[key] for key in ("source_sha256", "metadata_sha256")), "Cowling observed source changed")
    source, _ = resampled_source(original, report["settings"]["source_spacing_kpc"])
    require(source_digest(source) == record["derived_source_sha256"], "Cowling derived source changed")
    stored = source | {key: arrays["source_"+key] for key in SOURCE_ARRAYS}
    require(source_digest(stored) == record["derived_source_sha256"], "Shared NPZ source differs from source digest")
    require(all(record["gravity"][key] == value for key, value in report["gravity"].items()), "Cowling shared gravity options differ")
    work = {"source": stored, "field": {"radius_kpc": arrays["gravity_radius_kpc"], "g0_kms2_kpc": arrays["force0"]},
            "star": {"phi2_kms2": arrays["star_phi"]}}
    identity = {"arrays_sha256": record["arrays_sha256"], "derived_source_sha256": record["derived_source_sha256"], "finite_arrays_checked": True}
    return identity, work


def zero_gravity_kernels(report, background, prefix, nodes):
    kernels, records = {}, {}
    for count in nodes:
        name = prefix+"_kernel_n"+str(count)
        arrays, record = bundle(name)
        require(record == report["kernels"][str(count)], name+": embedded kernel metadata differs")
        require(record["model"] == "Cowling_J_equal_zero", name+": zero-gravity kernel model mismatch")
        require(record["shared_background"] == report["shared_background"], name+": shared background differs")
        require(record["settings"] == report["settings"] | {"nodes": count}, name+": settings differ")
        validate_radius(arrays, record["settings"])
        require(arrays["kernel"].shape == (count, count-2) and np.all(arrays["kernel"] == 0), name+": J must be exactly zero")
        require(record["kernel_is_exactly_zero"], name+": zero-J flag is false")
        expected = saved_arrays(background | {"radius": arrays["radius"]}, arrays["kernel"])
        require(set(expected) == set(arrays) and all(np.array_equal(arrays[key], expected[key]) for key in arrays), name+": not sampled from the shared background")
        kernels[count], records[name] = arrays, artifact_record(name, record)
    return kernels, records


def cowling_kernels(report, background):
    kernels, records = zero_gravity_kernels(report, background, "cowling_refinement", COWLING_NODES)
    differences = nested_background_check(kernels)
    require(all(value == 0 for pair in differences.values() for value in pair.values()), "Cowling backgrounds are not exact shared samples")
    return kernels, {"records": records, "nested_background_maximum_differences": differences}


def canonical_work(kernel, record):
    radius = kernel["radius"]
    return {"radius": radius, "derivative": derivative_matrix(radius), "norm_weights": norm_weights(radius),
            "settings": record["settings"], "pattern": record["pattern_kms_kpc"],
            "kernel_input_sha256": kernel_input_digest(kernel)}


def zero_gravity_case(entry, report, kernel):
    name, count, pattern, step = entry
    arrays, record = bundle(name)
    require(record == report["cases"][name], name+": embedded case metadata differs")
    require(record["kernel"] == report["kernels"][str(count)], name+": linked kernel metadata differs")
    require(record["model"] == report["model"] and record["fluid_scheme"] == SCHEME, name+": model/scheme mismatch")
    require(record["settings"] == report["settings"] | {"nodes": count}, name+": settings differ")
    require(record["pattern_kms_kpc"] == PATTERNS[pattern] and record["step_myr"] == step, name+": pattern/time step mismatch")
    require(record["code_sha256_start"] == report["code_sha256_start"], name+": code snapshot differs")
    validate_evolution_arrays(arrays, record["settings"])
    require(np.all(np.any(np.isclose(arrays["time_myr"][:, None], HORIZONS, rtol=0., atol=1e-10), axis=0)), name+": missing horizon")
    validate_operator(record, canonical_work(kernel, record))
    csr = record["csr_conversion"]
    require(csr["matrix_entries_identical"] and not csr["coefficient_truncation"] and csr["complex_matvec_relative_difference"] <= 1e-13, name+": stored CSR control failed")
    return artifact_record(name, record) | {"canonical_operator_checked": True, "stored_CSR_control_passes": True}


def cowling_horizons(report):
    expected = {str(int(value)) for value in HORIZONS}
    regions = {"whole_domain", "selected_region", "inner_region"}
    for pattern in PATTERNS:
        pairs = report["spatial_comparisons"][pattern]
        require(set(pairs) == {str(a)+"_to_"+str(b) for a, b in zip(COWLING_NODES[:-1], COWLING_NODES[1:])}, "Cowling refinement pairs differ")
        require(all(set(row) == expected for row in pairs.values()), "Cowling spatial horizons differ")
        require(all(set(row) == regions for pair in pairs.values() for row in pair.values()), "Cowling spatial regions differ")
        require(set(report["temporal_comparisons"][pattern]) == regions, "Cowling temporal regions differ")
        require(all(set(row) == expected for row in report["temporal_comparisons"][pattern].values()), "Cowling temporal horizons differ")


def cowling_audit():
    report = cowling_header()
    shared, background = cowling_shared(report)
    kernels, records = cowling_kernels(report, background)
    cases = {entry[0]: zero_gravity_case(entry, report, kernels[entry[1]]) for entry in cowling_entries()}
    cowling_horizons(report)
    return {"summary_sha256": file_digest(OUTPUT/"cowling_refinement.json"), "shared_background": shared,
            "kernels": records, "trajectories": cases, "case_count": len(cases),
            "scope": "Separate Cowling schema: J is checked exactly zero. Canonical equation/input operator digests are recomputed using production D/H and kernel_input_digest, without assembling dense A or repeating evolution. Assembled BLAS digests and CSR checks remain stored diagnostics; no physical/full-gravity convergence is inferred."}
