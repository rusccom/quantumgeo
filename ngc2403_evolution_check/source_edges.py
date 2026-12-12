"""Measure the actual interpolated gravitational source outside the fluid annulus."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from gqumond_disk_check.density_profile import radial_profile, surface_density
from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.dynamics import unpack_state
from ngc2403_evolution_check.kernel import source_direction
from ngc2403_gravity_response import load_source


def evaluation_grid(source, edges, spacing):
    end = source["radius_kpc"][-1]
    broad = np.linspace(0., end, int(np.ceil(end/spacing))+1)
    count = int(np.ceil(.4/(spacing/20)))+1
    local = [np.linspace(max(0., edge-.2), min(end, edge+.2), count) for edge in edges]
    return np.unique(np.r_[broad, *local, edges])


def evaluation_context(source, radius, spacing=.002):
    edges = radius[[0, -1]]
    probe = evaluation_grid(source, edges, spacing)
    gas = radial_profile(source["radius_kpc"], source["gas_surface0_msun_pc2"])
    hi = radial_profile(source["radius_kpc"], source["gas_hi_surface0_msun_pc2"])
    outside = (probe < edges[0]) | (probe > edges[1])
    near = outside & (np.minimum(abs(probe-edges[0]), abs(probe-edges[1])) <= .2)
    return {"source": source, "radius": radius, "probe": probe, "outside": outside, "near": near,
            "gas": surface_density(probe, gas), "hi": surface_density(probe, hi),
            "far": outside & ~near}


def interpolated_source(values, context):
    source = context["source"]
    perturbation = source_direction(values, context)
    ratio = perturbation/source["gas_surface0_msun_pc2"]
    spline = CubicSpline(source["radius_kpc"], ratio, bc_type=((1, 0j), (1, 0j)))
    density = context["gas"]*spline(context["probe"])
    return density, spline


def exterior_details(fraction, context):
    probe, edges = context["probe"], context["radius"][[0, -1]]
    exterior_indices = np.flatnonzero(context["outside"])
    maximum_index = exterior_indices[np.argmax(fraction[exterior_indices])]
    return {"exterior_peak_radius_kpc": float(probe[maximum_index]),
            "inner_exterior_max_abs_S": float(np.max(fraction[probe < edges[0]])),
            "outer_exterior_max_abs_S": float(np.max(fraction[probe > edges[1]]))}


def source_measures(values, context):
    density, spline = interpolated_source(values, context)
    fraction = abs(density/context["hi"])
    exterior, peak = context["outside"], float(np.max(abs(values)))
    weighted = 2*np.pi*1e6*context["probe"]*abs(density)
    mass = lambda mask: float(np.trapezoid(np.where(mask, weighted, 0.), context["probe"]))
    inside_mass, outside_mass = mass(~exterior), mass(exterior)
    maximum = float(np.max(fraction[exterior]))
    return {"state_max_abs_S": peak, "exterior_max_abs_S": maximum, **exterior_details(fraction, context),
            "exterior_peak_over_state_peak": maximum/peak if peak else 0.,
            "near_edge_max_abs_S": float(np.max(fraction[context["near"]])),
            "far_exterior_max_abs_S": float(np.max(fraction[context["far"]])),
            "interior_L1_harmonic_mass_msun": inside_mass, "exterior_L1_harmonic_mass_msun": outside_mass,
            "exterior_over_interior_L1_mass": outside_mass/inside_mass if inside_mass else 0.,
            "global_endpoint_value_max": float(np.max(abs(spline(context["source"]["radius_kpc"][[0, -1]])))),
            "global_endpoint_derivative_max_per_kpc": float(np.max(abs(spline(context["source"]["radius_kpc"][[0, -1]], 1))))}


def snapshot_records(saved, context):
    values = unpack_state(saved["states"], len(saved["radius"]))
    density, velocity = saved["max_density_fraction"], saved["max_velocity_fraction"]
    output = []
    for index, time in enumerate(saved["time_myr"]):
        status = "amplitude_gates_pass_only" if density[index] <= .3 and velocity[index] <= .2 else "formal_linear_only"
        record = source_measures(values["S"][index], context)
        output.append({"time_myr": float(time), "status": status, **record})
    return output


def subset_summary(records):
    keys = ("exterior_max_abs_S", "exterior_peak_over_state_peak", "far_exterior_max_abs_S", "exterior_over_interior_L1_mass")
    return {key: {"maximum": max(record[key] for record in records),
                  "time_myr": max(records, key=lambda record: record[key])["time_myr"]} for key in keys}


def refinement_check(saved, source, records):
    indices = {len(records)-1, max(range(len(records)), key=lambda i: records[i]["exterior_peak_over_state_peak"])}
    indices.add(max(range(len(records)), key=lambda i: records[i]["exterior_max_abs_S"]))
    passing = [i for i, row in enumerate(records) if row["status"] == "amplitude_gates_pass_only"]
    indices.update(passing[-1:])
    context = evaluation_context(source, saved["radius"], .001)
    values = unpack_state(saved["states"], len(saved["radius"]))["S"]
    output = []
    for index in sorted(indices):
        fine = source_measures(values[index], context)
        keys = ("exterior_max_abs_S", "exterior_peak_over_state_peak", "exterior_over_interior_L1_mass")
        changes = {key: abs(fine[key]-records[index][key]) for key in keys}
        output.append({"time_myr": records[index]["time_myr"], "absolute_changes": changes})
    return {"broad_spacing_kpc": [.002, .001], "edge_spacing_kpc": [.0001, .00005], "probes": output}


def evaluate_case(path, source):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["source_sha256"] != source["source_sha256"]:
        raise ValueError("The saved time evolution uses a different source")
    with np.load(path) as archive:
        saved = {key: archive[key] for key in archive.files}
    context = evaluation_context(source, saved["radius"])
    records = snapshot_records(saved, context)
    passing = [row for row in records if row["status"] == "amplitude_gates_pass_only"]
    return {"run_file": path.name, "run_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "pattern_kms_kpc": metadata["pattern_kms_kpc"], "domain_kpc": saved["radius"][[0, -1]].tolist(),
            "summary_all_formal_states": subset_summary(records), "summary_amplitude_passing": subset_summary(passing),
            "last_amplitude_passing_snapshot": passing[-1], "grid_refinement": refinement_check(saved, source, records),
            "snapshots": records}


def run():
    source = load_source()
    paths = sorted(path for path in OUTPUT.glob("evolution_*.npz") if path.with_suffix(".json").exists())
    if not paths:
        raise FileNotFoundError("No completed evolution snapshots are available")
    records = {path.stem: evaluate_case(path, source) for path in paths}
    scope = "Measure existing interpolation without modifying it. Source_direction zeros exterior table entries; gravity reinterpolates the ratio globally. L1 mass is 2pi integral R|Sigma2|dR, not net mass; an m2 harmonic has zero signed azimuthal mass. Amplitude gates alone do not establish nonlinear validity."
    report = {"status": "completed", "source_sha256": source["source_sha256"], "scope": scope,
              "interpolation_domain_kpc": source["radius_kpc"][[0, -1]].tolist(),
              "far_exterior_distance_kpc": .2, "beyond_source_table": "The actual gravity source harmonic is exactly zero.",
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "cases": records}
    (OUTPUT/"source_edges.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print({name: record["summary_amplitude_passing"] for name, record in records.items()}, flush=True)


if __name__ == "__main__":
    run()
