"""Precompute one physical linear gravity operator for repeated time evolution."""
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_gravity_response import load_source, prepare_background
from ngc2403_gravity_response.linear import prepare_linear
from ngc2403_evolution_check.config import BASE, GRAVITY, OUTPUT, SCOPE
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_evolution_check.provenance import implementation_hashes, source_digest
from ngc2403_evolution_check.height_fields import (
    averaged_background, averaged_stellar, averaged_tangent, projection_metadata, receiver_for)


def kernel_background(settings, gravity=None):
    source, _ = resampled_source(load_source(), settings["source_spacing_kpc"])
    zero = np.zeros_like(source["radius_kpc"], dtype=complex)
    axis = source | {"star_surface2_msun_pc2": zero, "gas_surface2_msun_pc2": zero}
    prepared = prepare_linear(prepare_background(axis, GRAVITY if gravity is None else gravity))
    radius = np.linspace(settings["inner_kpc"], settings["outer_kpc"], settings["nodes"])
    work = {"source": source, "prepared": prepared, "zero": zero, "radius": radius, "settings": settings}
    return work | {"receiver": receiver_for(work, 2, radius)}


def preparation(settings, gravity=None):
    work = kernel_background(settings, gravity)
    field, star = averaged_background(work), averaged_stellar(work)
    return work | {"field": field, "star": star}


def source_direction(values, work):
    source, radius = work["source"], work["radius"]
    r = source["radius_kpc"]
    inside = (r > radius[0]) & (r < radius[-1])
    direction = np.zeros_like(r, dtype=complex)
    direction[inside] = CubicSpline(radius, values, bc_type="natural")(r[inside])
    return direction*source["gas_hi_surface0_msun_pc2"]


def direct_potential(values, work):
    field = averaged_tangent(work["zero"], source_direction(values, work), work)
    return field["phi2_kms2"]


def column_response(index, work):
    values = np.zeros(len(work["radius"]))
    values[index+1] = 1.
    column = direct_potential(values, work)
    if np.max(abs(column.imag)) > 1e-9*max(np.max(abs(column.real)), 1e-20):
        raise ValueError("Axisymmetric gravity operator is not phase-real")
    return index, column.real


def kernel_columns(work, name):
    count = len(work["radius"])
    matrix = np.zeros((count, count-2))
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, column in pool.map(lambda index: column_response(index, work), range(count-2)):
            matrix[:, index] = column
            if (index+1) % 16 == 0 or index == count-3:
                np.savez_compressed(OUTPUT/(name+"_checkpoint.npz"), matrix=matrix, completed_columns=index+1)
                print(name, index+1, "/", count-2, "seconds", round(perf_counter()-started, 1), flush=True)
    return matrix


def superposition_check(work, matrix):
    radius = work["radius"]
    x = (radius-radius[0])/(radius[-1]-radius[0])
    values = np.sin(7*np.pi*x)+.3j*np.sin(13*np.pi*x)
    direct, predicted = direct_potential(values, work), matrix@values[1:-1]
    relative = float(np.max(abs(direct-predicted))/np.max(abs(direct)))
    return {"complex_superposition_relative_error": relative, "passes": relative < 1e-8,
            "scope": "Exact basis superposition within this radial interpolation; separate from spatial convergence."}


def saved_arrays(work, matrix):
    radius, source, field = work["radius"], work["source"], work["field"]
    potential_radius = field["radius_kpc"]
    return {"radius": radius, "kernel": matrix,
            "star_phi": CubicSpline(work["star"]["radius_kpc"], work["star"]["phi2_kms2"])(radius),
            "force0": CubicSpline(potential_radius, field["g0_kms2_kpc"])(radius),
            "force0_prime": CubicSpline(potential_radius, field["g0_kms2_kpc"])(radius, 1),
            "log_surface": CubicSpline(source["radius_kpc"], np.log(source["gas_hi_surface0_msun_pc2"]))(radius),
            "log_surface_prime": CubicSpline(source["radius_kpc"], np.log(source["gas_hi_surface0_msun_pc2"]))(radius, 1),
            "log_surface_second": CubicSpline(source["radius_kpc"], np.log(source["gas_hi_surface0_msun_pc2"]))(radius, 2)}


def sampling_record(radius, gravity_radius, source_radius):
    centers = (gravity_radius[:-1]+gravity_radius[1:])/2
    local = np.interp(radius, centers, np.diff(gravity_radius))
    step = radius[1]-radius[0]
    return {"fluid_spacing_kpc": float(step), "largest_gravity_spacing_kpc": float(np.max(local)),
            "largest_gravity_to_fluid_spacing_ratio": float(np.max(local)/step),
            "source_table_spacing_kpc": float(np.max(np.diff(source_radius))),
            "all_direction_operator_convergence_established": False,
            "scope": "A basis can vary on one fluid cell. Complex superposition or smooth-direction convergence does not resolve narrow basis columns; direct radial quadrature refinement is required."}


def code_hashes():
    folders = (Path(__file__).parent, Path("ngc2403_gravity_response"))
    paths = [path for folder in folders for path in folder.glob("*.py")]
    paths += [Path("gqumond_disk_check/multipoles.py")]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def kernel_report(settings, work, check, code_start):
    source = work["source"]
    return {"settings": settings, "gravity": work["prepared"]["options"], "source_sha256": source["source_sha256"],
            "metadata_sha256": source["metadata_sha256"], "validation": check, "scope": SCOPE,
            "projection": projection_metadata(work),
            "source_sampling": source["source_sampling"], "derived_source_sha256": source_digest(source),
            "code_sha256": code_start, "code_sha256_at_save": implementation_hashes(),
            "compute": {"column_workers": 4, "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                        "parallel_validation": "ngc2403_gravity_response/results/thread_columns_benchmark.json"}}


def build(settings, name=None, gravity=None):
    OUTPUT.mkdir(exist_ok=True)
    code_start = implementation_hashes()
    name = name or "kernel_n"+str(settings["nodes"])+"_outer"+str(settings["outer_kpc"]).replace(".", "p")+"_height"
    work = preparation(settings, gravity)
    matrix = kernel_columns(work, name)
    check = superposition_check(work, matrix)
    report = kernel_report(settings, work, check, code_start)
    report["radial_sampling"] = sampling_record(work["radius"], work["prepared"]["radius_kpc"], work["source"]["radius_kpc"])
    if not check["passes"]:
        raise ValueError("Gravity kernel failed superposition validation")
    np.savez_compressed(OUTPUT/(name+".npz"), **saved_arrays(work, matrix))
    report["arrays_sha256"] = hashlib.sha256((OUTPUT/(name+".npz")).read_bytes()).hexdigest()
    (OUTPUT/(name+".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(name, "completed", check, flush=True)


if __name__ == "__main__":
    options = BASE | {"nodes": int(sys.argv[1]) if len(sys.argv) > 1 else BASE["nodes"]}
    if len(sys.argv) > 2:
        options["outer_kpc"] = float(sys.argv[2])
    build(options)
