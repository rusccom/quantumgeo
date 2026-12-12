"""Projected GQ tangent and continuous reciprocity controls on smooth sources."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ngc2403_evolution_check.config import GRAVITY, OUTPUT
from ngc2403_evolution_check.height_pairing import matrix_record, planar_pairing, projected_fields, volume_pairing
from ngc2403_evolution_check.kernel import source_direction
from ngc2403_evolution_check.provenance import implementation_hashes, source_digest
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source, prepare_background
from ngc2403_gravity_response.linear import linear_harmonic, normalized_direction, prepare_linear
from ngc2403_gravity_response.solver import solve_response

NAME = "height_gravity_controls"
TARGETS = {"potential_receiver_relative": .001, "force_receiver_relative": .005,
           "projected_tangent_relative": 1e-6, "bilinear_relative": .001}
OPTIONS = GRAVITY | {"radial_count": 1801, "max_degree": 512, "angular_count": 768,
                    "radial_refinement": {"inner_kpc": .25, "outer_kpc": 12.5, "step_kpc": .0025}}


def code_hashes():
    paths = [Path(__file__), Path(__file__).with_name("height_pairing.py"),
             Path("ngc2403_gravity_response/receiver.py")]
    return implementation_hashes() | {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def source_directions(source):
    radius = np.linspace(.5, 12., 129)
    x = (radius-radius[0])/(radius[-1]-radius[0])
    envelope = np.sin(np.pi*x)**4
    values = {"smooth_real": .03*envelope,
              "smooth_complex": .03*envelope*(1+.25*np.cos(4*np.pi*x))*np.exp(.6j*x)}
    work = {"source": source, "radius": radius}
    return {name: source_direction(value, work) for name, value in values.items()}


def preparation():
    source, invariance = resampled_source(load_source(), .0015625)
    zero = np.zeros_like(source["radius_kpc"], complex)
    axis = source | {"star_surface2_msun_pc2": zero, "gas_surface2_msun_pc2": zero}
    prepared = prepare_linear(prepare_background(axis, OPTIONS))
    return {"prepared": prepared, "original_source": source, "zero": zero,
            "directions": source_directions(source), "invariance": invariance}


def initial_report(work, start):
    source = work["original_source"]
    return {"status": "in_progress", "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": source["source_sha256"], "metadata_sha256": source["metadata_sha256"],
            "derived_source_sha256": source_digest(source), "source_sampling": source["source_sampling"],
            "source_invariance": work["invariance"], "gravity": work["prepared"]["options"],
            "code_sha256_start": start, "prespecified_targets": TARGETS, "controls": {},
            "scope": "Two smooth gas directions and one mixed stellar/gas tangent probe of the same axisymmetric GQ action. Sources use the natural fluid cubic and the runtime clamped gas-ratio spline. Receiver projection, 3D reciprocity and planar/volume agreement are distinct checks; this is not all-direction operator, fluid evolution, vertical hydrostatic or galaxy validation.",
            "source_units": "Actual reconstructed deltaSigma in Msun/kpc^2; pairings omit the common real-m2 azimuthal pi factor.",
            "physical_hypothesis_validated": False}


def save(report, arrays):
    path = OUTPUT/(NAME+".npz")
    np.savez_compressed(path, **arrays)
    report["arrays_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUTPUT/(NAME+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def relative_fields(first, second, radius):
    regions = {"whole": np.ones(len(radius), bool), "selected": (radius >= 2.) & (radius <= 4.5)}
    return {region: {key: float(np.max(abs(first[key][mask]-second[key][mask]))/max(np.max(abs(second[key][mask])), 1e-30))
                     for key in ("potential", "first")} for region, mask in regions.items()}


def refinement_record(first, second, radius):
    differences = {name: relative_fields(first[name], second[name], radius) for name in first}
    maximum = {key: max(values[key] for case in differences.values() for values in case.values())
               for key in ("potential", "first")}
    return {"directions": differences, "maximum_relative_difference": maximum,
            "passes": maximum["potential"] <= TARGETS["potential_receiver_relative"] and maximum["first"] <= TARGETS["force_receiver_relative"]}


def receiver_controls(work, fields, report, arrays):
    radius = np.linspace(.5, 12., 129)
    arrays["receiver_radius_kpc"] = radius
    profiles = {}
    for order in (64, 128, 256):
        profiles[order] = projected_fields(work["prepared"], fields, radius, order)
        arrays.update({"receiver"+str(order)+"__"+name+"__"+key: value for name, values in profiles[order].items() for key, value in values.items()})
        print("receiver", order, "completed", flush=True)
    report["controls"]["receiver_quadrature"] = {str(a)+"_to_"+str(b): refinement_record(profiles[a], profiles[b], radius)
                                                 for a, b in ((64, 128), (128, 256))}
    save(report, arrays)


def full_pair(prepared, star, gas):
    normalized, scale = normalized_direction(prepared, star, gas)
    step = 1e-4/.1
    records = {}
    for name, sign in (("plus", 1.), ("minus", -1.)):
        source = normalized | {"star_surface2_msun_pc2": sign*step*normalized["star_surface2_msun_pc2"]}
        changed = prepared | {"source": source}
        records[name] = solve_response(changed, sign*step*normalized["gas_surface2_msun_pc2"])["harmonics"][2]
        print("full action", name, "completed", flush=True)
    return {key: scale*(records["plus"][key]-records["minus"][key])/(2*step) for key in records["plus"]}


def tangent_control(work, report, arrays):
    star = .02*work["original_source"]["star_surface2_msun_pc2"]
    gas = work["directions"]["smooth_complex"]
    fields = {"analytic": linear_harmonic(work["prepared"], star, gas),
              "full_difference": full_pair(work["prepared"], star, gas)}
    radius = arrays["receiver_radius_kpc"]
    projected = projected_fields(work["prepared"], fields, radius, 128)
    differences = relative_fields(projected["analytic"], projected["full_difference"], radius)
    maximum = max(value for region in differences.values() for value in region.values())
    report["controls"]["projected_tangent"] = {"probe_peak_surface_fraction": 1e-4, "relative_differences": differences,
                                               "passes": maximum <= TARGETS["projected_tangent_relative"]}
    arrays.update({"tangent__"+name+"__"+key: value for name, values in projected.items() for key, value in values.items()})
    arrays["tangent_star_direction"] = star
    save(report, arrays)


def relative_matrix(first, second):
    return float(np.linalg.norm(first-second)/max(np.linalg.norm(second), 1e-30))


def reciprocity_control(work, fields, report, arrays):
    volume, details = volume_pairing(work["prepared"], fields, work["directions"])
    planar = []
    for step in (.25, .125):
        matrix, saved = planar_pairing(work["prepared"], fields, work["directions"], step)
        planar.append(matrix)
        arrays.update({"pairing_step"+str(step)+"__"+key: value for key, value in saved.items()})
        print("planar pairing", step, "completed", flush=True)
    measures = {"volume_reciprocity": matrix_record(volume), "planar_reciprocity": matrix_record(planar[-1]),
                "planar_radial_refinement_relative": relative_matrix(planar[0], planar[1]),
                "planar_to_volume_relative_difference": relative_matrix(planar[-1], volume), "volume_quadrature": details}
    errors = [measures[key]["relative_Hermitian_defect"] for key in ("volume_reciprocity", "planar_reciprocity")]
    errors += [measures["planar_radial_refinement_relative"], measures["planar_to_volume_relative_difference"]]
    errors += [details["Simpson_to_trapezoid_relative_difference"]]
    measures["passes"] = max(errors) <= TARGETS["bilinear_relative"]
    report["controls"]["continuous_reciprocity"] = measures
    arrays.update(pairing_volume=volume, pairing_planar_coarse=planar[0], pairing_planar_fine=planar[1])
    save(report, arrays)


def completed_status(report):
    report["code_sha256_at_save"] = code_hashes()
    unchanged = report["code_sha256_start"] == report["code_sha256_at_save"]
    controls = report["controls"]
    passed = all(row["passes"] for row in controls["receiver_quadrature"].values())
    passed = passed and controls["projected_tangent"]["passes"] and controls["continuous_reciprocity"]["passes"]
    report.update(status="completed_projected_GQ_controls", implementation_unchanged_during_run=unchanged,
                  passes_requested_controls=passed and unchanged)


def run():
    start, started = code_hashes(), perf_counter()
    work = preparation()
    report = initial_report(work, start)
    arrays = {"source_radius_kpc": work["original_source"]["radius_kpc"]} | work["directions"]
    fields = {name: linear_harmonic(work["prepared"], work["zero"], value) for name, value in work["directions"].items()}
    receiver_controls(work, fields, report, arrays)
    reciprocity_control(work, fields, report, arrays)
    tangent_control(work, report, arrays)
    completed_status(report)
    report["runtime_seconds"] = perf_counter()-started
    save(report, arrays)
    print("completed", report["passes_requested_controls"], "seconds", report["runtime_seconds"], flush=True)
    return report


if __name__ == "__main__":
    run()
