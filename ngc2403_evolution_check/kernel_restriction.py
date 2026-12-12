"""Exact nested natural-cubic source transfer of a previously built kernel."""
import hashlib
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.kernel import (
    code_hashes, direct_potential, kernel_background, sampling_record, source_direction, superposition_check)
from ngc2403_evolution_check.run import load_kernel


def transfer_matrix(fine, coarse_nodes):
    if coarse_nodes < 3 or (len(fine)-1) % (coarse_nodes-1):
        raise ValueError("Coarse knots must be an integer-stride subset of the fine uniform knots")
    stride = (len(fine)-1)//(coarse_nodes-1)
    indices = np.arange(0, len(fine), stride)
    coarse = fine[indices]
    if not np.allclose(np.diff(fine), fine[1]-fine[0], rtol=1e-10, atol=1e-13):
        raise ValueError("The nested transfer requires uniform grids")
    cardinal = np.eye(len(coarse))[:, 1:-1]
    transfer = CubicSpline(coarse, cardinal, axis=0, bc_type="natural")(fine[1:-1])
    return indices, transfer


def mapping_check(source, fine, coarse, transfer):
    maximum = 0.
    for index in range(len(coarse)-2):
        values = np.zeros(len(coarse))
        values[index+1] = 1.
        lifted = np.r_[0., transfer[:, index], 0.]
        direct = source_direction(values, {"source": source, "radius": coarse})
        predicted = source_direction(lifted, {"source": source, "radius": fine})
        maximum = max(maximum, float(np.max(abs(direct-predicted))/np.max(abs(direct))))
    return {"maximum_source_column_relative_difference": maximum, "all_coarse_columns_checked": len(coarse)-2,
            "passes": maximum < 1e-11,
            "identity": "A natural cubic on coarse knots is the unique natural cubic interpolant on any nested finer knots. The source-table sampling and receiver restriction therefore commute with this transfer."}


def direct_checks(work, matrix):
    result = {}
    for column in (0, matrix.shape[1]//2, matrix.shape[1]-1):
        values = np.zeros(len(work["radius"]))
        values[column+1] = 1.
        reference = direct_potential(values, work)
        result[str(column)] = float(np.max(abs(matrix[:, column]-reference))/np.max(abs(reference)))
    return {"relative_differences": result, "passes": max(result.values()) < 1e-9}


def save_restriction(name, arrays, report):
    np.savez_compressed(OUTPUT/(name+".npz"), **arrays)
    report["arrays_sha256"] = hashlib.sha256((OUTPUT/(name+".npz")).read_bytes()).hexdigest()
    report["compute"] = {"method": "nested natural-cubic transfer", "parent_compute": report["compute"]}
    (OUTPUT/(name+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def restrict(name, coarse_nodes, target_name):
    fine, metadata = load_kernel(name)
    indices, transfer = transfer_matrix(fine["radius"], coarse_nodes)
    arrays = {key: value[indices] for key, value in fine.items() if key != "kernel"}
    arrays["kernel"] = fine["kernel"][indices]@transfer
    settings = metadata["settings"] | {"nodes": coarse_nodes}
    work = kernel_background(settings, metadata["gravity"])
    mapping = mapping_check(work["source"], fine["radius"], arrays["radius"], transfer)
    checks = {"source_mapping": mapping, "direct_columns": direct_checks(work, arrays["kernel"])}
    validation = superposition_check(work, arrays["kernel"])
    if not validation["passes"] or not all(check["passes"] for check in checks.values()):
        raise ValueError("The nested source transfer failed independent direct checks")
    report = metadata | {"settings": settings, "validation": validation, "nested_transfer": checks,
                         "derived_from": name, "parent_npz_sha256": hashlib.sha256((OUTPUT/(name+".npz")).read_bytes()).hexdigest(),
                         "code_sha256": code_hashes()}
    report["radial_sampling"] = sampling_record(arrays["radius"], work["prepared"]["radius_kpc"], work["source"]["radius_kpc"])
    save_restriction(target_name, arrays, report)
    print(target_name, validation, checks, flush=True)


if __name__ == "__main__":
    restrict(sys.argv[1], int(sys.argv[2]), sys.argv[3])
