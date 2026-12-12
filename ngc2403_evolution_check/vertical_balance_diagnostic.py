"""Conditional vertical support of the fixed gas profile in the same GQ field."""
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import lpmv

from ngc2403_evolution_check.config import BASE, GRAVITY, OUTPUT
from ngc2403_evolution_check.provenance import SOURCE_ARRAYS, implementation_hashes, source_digest
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source, prepare_background
from ngc2403_gravity_response.receiver import coefficient_arrays, hermite_weights, interpolate_chunk
from ngc2403_gravity_response.solver import solve_response

NAME = "vertical_balance_diagnostic"
CYLINDRICAL = np.array([.5, 1., 2., 3., 4.5, 6., 8., 10., 12.])
HEIGHTS = np.array([.05, .1, .25, .5, 1., 2., 3., 4., 6.])
TARGETS = {"local_force_joint_refinement": .005, "internal_gradient": 1e-5}
PRIMARY = "https://repository.ias.ac.in/14179/1/330.pdf"


def code_hashes():
    path = Path(__file__).resolve()
    return implementation_hashes() | {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}


def cases():
    refined = GRAVITY | {"max_degree": 768, "angular_count": 1536,
                        "radial_refinement": {"inner_kpc": .25, "outer_kpc": 12.5, "step_kpc": .00125}}
    return {"baseline": GRAVITY, "joint_refined": refined}


def axis_source():
    source, checks = resampled_source(load_source(), BASE["source_spacing_kpc"])
    derived_hash = source_digest(source)
    zero = np.zeros_like(source["radius_kpc"], complex)
    source = source | {"star_surface2_msun_pc2": zero, "gas_surface2_msun_pc2": zero}
    return source, {"continuous_source_invariance": checks, "derived_source_sha256": derived_hash,
                    "axis_source_sha256": source_digest(source)}


def point_geometry(radius, degree, cylindrical, vertical):
    cylindrical, vertical = np.broadcast_arrays(cylindrical, vertical)
    spherical = np.hypot(cylindrical, vertical).ravel()[:, None]
    if np.any(spherical < radius[0]) or np.any(spherical > radius[-1]):
        raise ValueError("Every local vertical diagnostic point must remain inside the radial grid")
    mu, sine = vertical.ravel()[:, None]/spherical, cylindrical.ravel()[:, None]/spherical
    return {"spherical": spherical, "mu": mu, "sin": sine,
            "basis": lpmv(0, degree[None, :], mu), "theta": lpmv(1, degree[None, :], mu),
            "shape": cylindrical.shape}


def local_fields(grid, cylindrical, vertical):
    radius, degree, solution = grid
    geometry = point_geometry(radius, degree, cylindrical, vertical)
    receiver = {"radial": radius, "degree": degree} | hermite_weights(radius, geometry["spherical"])
    values, first = interpolate_chunk(coefficient_arrays(solution, receiver), receiver, slice(None))
    values, first = values[:, 0, :], first[:, 0, :]
    potential = np.sum(values*geometry["basis"], axis=-1)
    force = np.sum(first*geometry["basis"]*geometry["mu"]
                   - values*geometry["theta"]*geometry["sin"]/geometry["spherical"], axis=-1)
    return {"potential": potential.real.reshape(geometry["shape"]),
            "gz": force.real.reshape(geometry["shape"])}


def relative_pointwise(first, second):
    return abs(first-second)/np.maximum(abs(second), 1e-30)


def gradient_control(grid, height, fields):
    differences, records = {}, {}
    for fraction in (.001, .0005):
        step = fraction*height
        plus = local_fields(grid, CYLINDRICAL[:, None], height*HEIGHTS[None, :]+step)["potential"]
        minus = local_fields(grid, CYLINDRICAL[:, None], height*HEIGHTS[None, :]-step)["potential"]
        numerical = (plus-minus)/(2*step)
        key = str(fraction)
        differences[key] = numerical
        records[key] = float(np.max(relative_pointwise(numerical, fields["gz"])))
    return {"step_over_height": records, "finest_passes": records["0.0005"] <= TARGETS["internal_gradient"],
            "scope": "Derivative of the same Hermite/Legendre interpolant; not independent gravity accuracy."}, differences


def evaluate_case(source, options):
    started = perf_counter()
    prepared = prepare_background(source, options)
    solution = solve_response(prepared)["harmonics"][0]
    grid = prepared["radius_kpc"], prepared["bases"][0]["degree"], solution
    fields = local_fields(grid, CYLINDRICAL[:, None], source["gas_height_kpc"]*HEIGHTS[None, :])
    checks, finite_difference = gradient_control(grid, source["gas_height_kpc"], fields)
    record = {"options": prepared["options"], "radial_nodes": len(prepared["radius_kpc"]),
              "internal_gradient": checks, "runtime_seconds": perf_counter()-started}
    fields.update({"fd_gz_"+key: value for key, value in finite_difference.items()})
    del grid, solution, prepared
    gc.collect()
    return record, fields


def height_mask():
    return (HEIGHTS >= .25) & (HEIGHTS <= 3.)


def radial_masks():
    return {"whole": np.ones(len(CYLINDRICAL), bool),
            "selected": (CYLINDRICAL >= 2.) & (CYLINDRICAL <= 4.5)}


def joint_refinement(first, second):
    relative = relative_pointwise(first["gz"], second["gz"])
    regions = {name: float(np.max(relative[np.ix_(mask, height_mask())])) for name, mask in radial_masks().items()}
    return {"maximum_pointwise_relative_by_region": regions, "all_sampled_heights_maximum": float(np.max(relative)),
            "passes_requested_points": max(regions.values()) <= TARGETS["local_force_joint_refinement"],
            "scope": "One joint radial/angular refinement at selected local points; no separate convergence order or certified error bound."}


def support_arrays(fields, height):
    required = height*fields["gz"]/(2*np.tanh(HEIGHTS)[None, :])
    model = np.broadcast_to(2*BASE["sound_kms"]**2/height*np.tanh(HEIGHTS)[None, :], required.shape)
    denominator = np.maximum(np.maximum(abs(fields["gz"]), abs(model)), 1e-30)
    return {"required_isothermal_speed_squared": required, "conditional_cs10_gz": model,
            "conditional_cs10_signed_residual": (fields["gz"]-model)/denominator,
            "required_over_assumed_speed_squared": required/BASE["sound_kms"]**2}


def support_row(radius, values, residual):
    low, high = float(np.min(values)), float(np.max(values))
    return {"radius_kpc": float(radius), "required_isothermal_speed_squared_range": [low, high],
            "required_speed_kms_range_if_nonnegative": [float(np.sqrt(low)), float(np.sqrt(high))] if low >= 0 else None,
            "relative_height_variation": (high-low)/max(abs(high), abs(low), 1e-30),
            "maximum_conditional_cs10_residual": float(np.max(abs(residual)))}


def support_summary(fields, arrays):
    mask = height_mask()
    rows = [support_row(radius, arrays["required_isothermal_speed_squared"][index, mask],
                        arrays["conditional_cs10_signed_residual"][index, mask])
            for index, radius in enumerate(CYLINDRICAL)]
    return {"rows_for_height_ratio_0p25_to_3": rows, "minimum_gz_above_midplane": float(np.min(fields["gz"])),
            "nonrestoring_sample_count": int(np.count_nonzero(fields["gz"] <= 0)),
            "vertical_dispersion_measured": False, "physical_pass_fail_assigned": False}


def initial_report(source, identity, hashes):
    return {"status": "in_progress", "source_sha256": source["source_sha256"], "metadata_sha256": source["metadata_sha256"],
            **identity, "code_sha256_start": hashes, "gas_height_kpc": source["gas_height_kpc"],
            "assumed_radial_sound_kms": BASE["sound_kms"], "prespecified_numerical_targets": TARGETS,
            "grids": {}, "assumptions": "Axisymmetric fixed sech^2(z/h_g) gas profile; vertical steady hydrostatic balance without vertical flow or other stress. Identifying the existing radial cs=10 with z-independent vertical pressure speed is an additional isotropic isothermal hypothesis, not an observed vertical dispersion.",
            "derivation": "dP/dz=-rho*dPhi/dz; for P=rho*c_z^2 with c_z independent of z and rho proportional to sech^2(z/h), c_req^2=h*g_z/[2*tanh(z/h)]. Here g_z=dPhi/dz is positive for restoring gravity above the plane; actual acceleration is -g_z. Exact isothermality requires c_req^2 independent of z at fixed R.",
            "nonisothermal_caution": "A z-dependent c_req is only a local isothermal support diagnostic. It is not the non-isothermal dispersion, which must also include d(c_z^2)/dz in the pressure gradient.",
            "primary_source": {"url": PRIMARY, "citation": "Banerjee & Jog (2007), ApJ 662,335, Eq.(1), discussion immediately following it; Eqs.(5)-(6) illustrate the tanh/sech^2 relation.", "use": "Hydrostatic balance and vertically constant dispersion only. Their Newtonian thin-slab Poisson equation is not used; g_z comes from the full current GQ potential."},
            "sampling": "Nine cylindrical radii and nine positive heights; numerical gate uses z/h from .25 to3. Other sampled heights are descriptive. No galaxy-fit or physical PASS is assigned.",
            "physical_hypothesis_validated": False, "local_gravity_error_bound_established": False}


def saved_arrays(source, profiles):
    arrays = {"radius_kpc": CYLINDRICAL, "height_over_h": HEIGHTS,
              "vertical_kpc": HEIGHTS*source["gas_height_kpc"]}
    arrays.update({"axis_source__"+key: source[key] for key in (*SOURCE_ARRAYS, "gas_surface2_msun_pc2")})
    arrays.update({"axis_source__"+key: np.asarray(source[key]) for key in ("star_height_kpc", "gas_height_kpc")})
    arrays.update({name+"__"+key: values for name, fields in profiles.items() for key, values in fields.items()})
    return arrays


def save_report(report, source, profiles):
    path = OUTPUT/(NAME+".npz")
    np.savez_compressed(path, **saved_arrays(source, profiles))
    report["arrays_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report["code_sha256_at_save"] = code_hashes()
    report["implementation_unchanged_during_run"] = report["code_sha256_start"] == report["code_sha256_at_save"]
    if "passes_requested_numerical_controls" in report:
        report["passes_requested_numerical_controls"] &= report["implementation_unchanged_during_run"]
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def finalize(report, profiles, height):
    report["joint_local_force_refinement"] = joint_refinement(profiles["baseline"], profiles["joint_refined"])
    for name, fields in profiles.items():
        support = support_arrays(fields, height)
        report["grids"][name]["conditional_vertical_support"] = support_summary(fields, support)
        fields.update(support)
    report["passes_requested_numerical_controls"] = report["joint_local_force_refinement"]["passes_requested_points"] and all(
        record["internal_gradient"]["finest_passes"] for record in report["grids"].values())
    report["status"] = "completed_conditional_vertical_diagnostic"


def run():
    hashes, started = code_hashes(), perf_counter()
    source, identity = axis_source()
    report, profiles = initial_report(source, identity, hashes), {}
    for name, options in cases().items():
        report["grids"][name], profiles[name] = evaluate_case(source, options)
        save_report(report, source, profiles)
        print(name, report["grids"][name]["internal_gradient"], flush=True)
    finalize(report, profiles, source["gas_height_kpc"])
    report["runtime_seconds"] = perf_counter()-started
    save_report(report, source, profiles)
    print("completed", report["passes_requested_numerical_controls"], report["joint_local_force_refinement"], flush=True)
    return report


if __name__ == "__main__":
    run()
