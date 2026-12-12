"""Compare physical amplitudes at common radii and times, without phase alignment."""
import json
import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.dynamics import unpack_state
from ngc2403_evolution_check.run import PATTERNS


def load_evolution(nodes, name):
    path = OUTPUT/("evolution_n"+str(nodes)+"_outer12p0_"+name+".npz")
    with np.load(path) as saved:
        radius, time, states = saved["radius"], saved["time_myr"], saved["states"]
    return radius, time, unpack_state(states, len(radius))


def compare_region(first, second, region):
    radius, times, coarse = first
    fine_radius, fine_times, fine = second
    if not np.allclose(times, fine_times, rtol=0, atol=1e-10):
        raise ValueError("Both resolutions must use identical output times")
    mask = (fine_radius >= region[0]) & (fine_radius <= region[1])
    target = fine_radius[mask]
    differences, peaks = {}, {}
    for key in ("U", "V", "S"):
        interpolated = CubicSpline(radius, coarse[key], axis=1)(target)
        differences[key] = np.max(abs(interpolated-fine[key][:, mask]), axis=1)
        peaks[key] = np.max(abs(fine[key][:, mask]), axis=1)
    return {"time": times, "difference": differences, "peak": peaks}


def horizon_record(comparison, until):
    selected = comparison["time"] <= until
    difference = {key: float(np.max(value[selected])) for key, value in comparison["difference"].items()}
    peak = {key: float(np.max(value[selected])) for key, value in comparison["peak"].items()}
    relative = {key: difference[key]/max(peak[key], 1e-12) for key in difference}
    passed = max(difference["U"], difference["V"]) <= .02 and relative["S"] <= .02
    return {"through_myr": until, "maximum_difference": difference, "relative_difference_over_fine_peak": relative,
            "passes_weak_control_target": passed,
            "target": {"velocity_kms": .02, "density_relative_to_horizon_peak": .02}}


def case_comparison(name):
    first, second = load_evolution(129, name), load_evolution(257, name)
    regions = {"whole_domain": [.5, 12.], "selected_region": [2., 4.5]}
    output = {}
    for region, bounds in regions.items():
        comparison = compare_region(first, second, bounds)
        output[region] = [horizon_record(comparison, stop) for stop in (20., 50., 100., 200., 300.)]
    return output


def annotate_runs(record):
    for name, comparisons in record["comparisons"].items():
        path = OUTPUT/("evolution_n257_outer12p0_"+name+".json")
        report = json.loads(path.read_text(encoding="utf-8"))
        passed = all(item["passes_weak_control_target"] for item in comparisons["whole_domain"])
        report["whole_annulus_spatial_targets_pass"] = passed
        report["spatial_refinement_artifact"] = "spatial_convergence.json"
        report["spatial_refinement_status"] = "All declared whole-annulus horizons pass" if passed else "Whole-annulus refinement targets fail; amplitude or residual screens do not validate the numerical trajectory."
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    record = {"radial_nodes": [129, 257], "source_grid_kpc": .025,
              "comparisons": {name: case_comparison(name) for name in PATTERNS},
              "scope": "Two spatial resolutions, with a separately established second-order acoustic control. No phase or amplitude alignment. Passing a finite horizon is not proof of all-time convergence or a nonlinear model.",
              "gravity_scope": "Same L512/r1801 gravity discretization; instantaneous source-force refinement is a separate diagnostic."}
    (OUTPUT/"spatial_convergence.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    annotate_runs(record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
