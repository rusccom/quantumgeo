"""Independent receiver and cylindrical-background refinement on one 3D field."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from ngc2403_evolution_check.config import BASE, GRAVITY, OUTPUT
from ngc2403_evolution_check.dynamics import equilibrium
from ngc2403_evolution_check.provenance import implementation_hashes, source_digest
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source, prepare_background
from ngc2403_gravity_response.linear import linear_harmonic, prepare_linear
from ngc2403_gravity_response.receiver import prepare_receiver, project_receiver
from ngc2403_gravity_response.solver import solve_response

NAME = "height_background_controls"
FLUID = np.linspace(.5, 12., 513)
TARGET = {"force0": .001, "omega_squared": .001, "kappa_squared": .001,
          "star_phi": .001, "star_first": .005}
CASES = {"candidate": (64, .005), "vertical_refined": (128, .005), "mesh_refined": (128, .0025)}


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    names = (Path(__file__).relative_to(root).as_posix(), "ngc2403_evolution_check/dynamics.py")
    return implementation_hashes() | {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def preparation():
    source, invariance = resampled_source(load_source(), BASE["source_spacing_kpc"])
    zero = np.zeros_like(source["radius_kpc"], complex)
    axis = source | {"star_surface2_msun_pc2": zero, "gas_surface2_msun_pc2": zero}
    prepared = prepare_linear(prepare_background(axis, GRAVITY))
    background = solve_response(prepared)["harmonics"][0]
    stellar = linear_harmonic(prepared, source["star_surface2_msun_pc2"], zero)
    return {"source": source, "invariance": invariance, "prepared": prepared,
            "fields": {0: background, 2: stellar}}


def projected(work, mode, radius, order):
    prepared, source = work["prepared"], work["source"]
    output = {key: np.empty(len(radius), complex) for key in ("potential", "first")}
    for start in range(0, len(radius), 64):
        selected = slice(start, start+64)
        receiver = prepare_receiver(prepared["radius_kpc"], prepared["bases"][mode], radius[selected],
                                    source["gas_height_kpc"], order)
        result = project_receiver(work["fields"][mode], receiver)
        for key in output:
            output[key][selected] = result[key]
    return output


def cylinder_grid(spacing):
    return np.linspace(.25, 12.5, int(round((12.5-.25)/spacing))+1)


def field_record(work, chosen):
    order, spacing = chosen
    radius = cylinder_grid(spacing)
    background, star = projected(work, 0, radius, order), projected(work, 2, radius, order)
    return {"radius": radius, "force0": background["first"].real,
            "phi0": background["potential"].real, "star_phi": star["potential"], "star_first": star["first"]}


def fluid_record(fields, source):
    force = CubicSpline(fields["radius"], fields["force0"])
    sigma = CubicSpline(source["radius_kpc"], np.log(source["gas_hi_surface0_msun_pc2"]))
    kernel = {"radius": FLUID, "force0": force(FLUID), "force0_prime": force(FLUID, 1),
              "log_surface": sigma(FLUID), "log_surface_prime": sigma(FLUID, 1), "log_surface_second": sigma(FLUID, 2)}
    background = equilibrium(kernel, BASE)
    star = {key: CubicSpline(fields["radius"], fields[key])(FLUID) for key in ("star_phi", "star_first")}
    return kernel | star | {"omega_squared": background["omega"]**2, "kappa_squared": background["kappa2"]}


def difference(first, second, key):
    error = abs(first[key]-second[key])
    pointwise = key in ("omega_squared", "kappa_squared")
    relative = error/abs(second[key]) if pointwise else error/max(float(np.max(abs(second[key]))), 1e-30)
    index = int(np.argmax(relative))
    return {"relative_difference": float(relative[index]), "radius_kpc": float(FLUID[index]),
            "maximum_absolute_difference": float(np.max(error)), "target": TARGET[key],
            "passes": bool(np.max(relative) <= TARGET[key]),
            "normalization": "pointwise positive refined value" if pointwise else "refined whole-domain peak"}


def comparison(first, second):
    errors = {key: difference(first, second, key) for key in TARGET}
    return {"components": errors, "all_pass": all(row["passes"] for row in errors.values()),
            "positive_omega_squared": bool(np.all(first["omega_squared"] > 0) and np.all(second["omega_squared"] > 0)),
            "positive_kappa_squared": bool(np.all(first["kappa_squared"] > 0) and np.all(second["kappa_squared"] > 0))}


def midplane_field(work, mode, radius):
    coefficients, basis = work["fields"][mode], work["prepared"]["bases"][mode]
    value = coefficients["potential_coefficients"]@basis["midplane"]
    first = coefficients["first_coefficients"]@basis["midplane"]
    spline = CubicHermiteSpline(work["prepared"]["radius_kpc"], value, first, extrapolate=False)
    return {"potential": spline(radius), "first": spline(radius, 1)}


def midplane_record(work):
    radius = cylinder_grid(.005)
    background, star = midplane_field(work, 0, radius), midplane_field(work, 2, radius)
    return {"radius": radius, "force0": background["first"].real,
            "phi0": background["potential"].real, "star_phi": star["potential"], "star_first": star["first"]}


def physical_change(averaged, midplane):
    output = {key: difference(midplane, averaged, key) for key in TARGET}
    for row in output.values():
        row.pop("passes")
        row.pop("target")
    speed = FLUID*(np.sqrt(averaged["omega_squared"])-np.sqrt(midplane["omega_squared"]))
    return {"components": output, "maximum_rotation_speed_change_kms": float(np.max(abs(speed))),
            "minimum_rotation_speed_change_kms": float(np.min(speed)), "maximum_signed_rotation_speed_change_kms": float(np.max(speed)),
            "scope": "Height-averaged versus midplane observables of the same computed 3D field, same mass, geometry, height and sound speed. These changes are not numerical-error gates, observations, refits or evidence of an observed-galaxy correction."}


def save_arrays(fields, fluids):
    arrays = {name+"__field__"+key: value for name, record in fields.items() for key, value in record.items()}
    arrays.update({name+"__fluid__"+key: value for name, record in fluids.items() for key, value in record.items()})
    path = OUTPUT/(NAME+".npz")
    if any(not np.all(np.isfinite(value)) for value in arrays.values()):
        raise ValueError("The background control generated nonfinite saved fields")
    np.savez_compressed(path, **arrays)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initial_report(work, code_start):
    source = work["source"]
    return {"status": "in_progress", "settings": BASE | {"nodes": len(FLUID)}, "gravity": work["prepared"]["options"],
            "source_sha256": source["source_sha256"], "metadata_sha256": source["metadata_sha256"],
            "derived_source_sha256": source_digest(source), "source_invariance": work["invariance"],
            "gas_height_kpc": source["gas_height_kpc"], "code_sha256_start": code_start,
            "cases": {name: {"receiver_order": chosen[0], "background_spacing_kpc": chosen[1]} for name, chosen in CASES.items()},
            "prespecified_targets": TARGET, "fluid_radius_kpc": [.5, 12.], "fluid_nodes": len(FLUID),
            "scope": "One axisymmetric 3D action solve and one stellar analytic tangent; only the gas-height receiver order and dense cylindrical background grid vary. Omega and kappa include the unchanged isothermal pressure correction. No self-gravity matrix, time evolution, vertical balance or observational validation is established.",
            "comparisons": {}, "physical_hypothesis_validated": False}


def finish_report(report, fields, fluids):
    pairs = {"vertical_order": ("candidate", "vertical_refined"),
             "cylindrical_background_mesh": ("vertical_refined", "mesh_refined"), "combined": ("candidate", "mesh_refined")}
    report["comparisons"] = {name: comparison(fluids[first], fluids[second]) for name, (first, second) in pairs.items()}
    report["same_3D_field_height_change"] = physical_change(fluids["candidate"], fluids["midplane"])
    report["minimum_background_values"] = {name: {key: float(np.min(value[key])) for key in ("omega_squared", "kappa_squared")} for name, value in fluids.items()}
    report["arrays_sha256"] = save_arrays(fields, fluids)
    report["code_sha256_at_save"] = code_hashes()
    report["implementation_unchanged_during_run"] = report["code_sha256_start"] == report["code_sha256_at_save"]
    report["all_pass"] = all(row["all_pass"] for row in report["comparisons"].values()) and report["implementation_unchanged_during_run"]
    report["status"] = "completed_height_background_controls"
    (OUTPUT/(NAME+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def run():
    started, code_start = perf_counter(), code_hashes()
    work = preparation()
    report, fields, fluids = initial_report(work, code_start), {}, {}
    print("3D background and stellar tangent ready", round(perf_counter()-started, 2), flush=True)
    for name, chosen in CASES.items():
        fields[name] = field_record(work, chosen)
        fluids[name] = fluid_record(fields[name], work["source"])
        print("projected", name, round(perf_counter()-started, 2), flush=True)
    fields["midplane"] = midplane_record(work)
    fluids["midplane"] = fluid_record(fields["midplane"], work["source"])
    report["runtime_seconds"] = perf_counter()-started
    finish_report(report, fields, fluids)
    print(NAME, "PASS", report["all_pass"], {name: {key: value["relative_difference"] for key, value in row["components"].items()} for name, row in report["comparisons"].items()}, flush=True)
    return report


if __name__ == "__main__":
    run()
