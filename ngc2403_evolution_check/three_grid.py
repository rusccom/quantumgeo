"""Three-grid differences on identical physical nodes and saved times."""
import hashlib
import json
from pathlib import Path

import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.radial_derivative import norm_weights
from ngc2403_evolution_check.refinement_summary import load_cases, load_pair
from ngc2403_evolution_check.run import PATTERNS


def kernels():
    return ["kernel_n"+str(nodes)+"_outer12p0_refined" for nodes in (129, 257, 513)]


def common_trajectories(pairs, pattern):
    coarse, middle = load_cases(pairs[0], pattern)
    repeated, fine = load_cases(pairs[1], pattern)
    if middle["metadata"] != repeated["metadata"]:
        raise ValueError("The middle trajectory must be identical in both comparisons")
    radius, times, _ = coarse["trajectory"]
    states = []
    for record in (coarse, middle, fine):
        nodes, saved_times, fields = record["trajectory"]
        stride = (len(nodes)-1)//(len(radius)-1)
        if not np.array_equal(nodes[::stride], radius) or not np.array_equal(times, saved_times):
            raise ValueError("Three-grid differences require identical shared radii and times")
        states.append({key: values[:, ::stride] for key, values in fields.items()})
    return {"radius": radius, "time": times, "states": states}


def norms(values, weights):
    return {"maximum": float(np.max(abs(values))),
            "weighted_rms": float(np.max(np.sqrt(abs(values)**2@weights/np.sum(weights))))}


def empirical_order(first, second):
    return float(np.log2(first/second)) if first > 0. and second > 0. else None


def component_record(work, selection, key):
    time, radial, weights = selection
    fields = [state[key][time][:, radial] for state in work["states"]]
    first, second = norms(fields[0]-fields[1], weights), norms(fields[1]-fields[2], weights)
    return {"129_to257": first, "257_to513": second,
            "observed_order": {name: empirical_order(first[name], second[name]) for name in first},
            "513_peak_on_common_nodes": float(np.max(abs(fields[2])))}


def region_record(work, bounds, until):
    radial = (work["radius"] >= bounds[0]) & (work["radius"] <= bounds[1])
    weights = norm_weights(work["radius"])[radial]
    selection = work["time"] <= until, radial, weights
    return {"through_myr": until, "shared_nodes": int(np.sum(radial)),
            "components": {key: component_record(work, selection, key) for key in ("U", "V", "S")}}


def case_records(pairs, pattern):
    work = common_trajectories(pairs, pattern)
    regions = {"whole_domain": [.5, 12.], "selected_region": [2., 4.5],
               "inner_boundary_0p5kpc": [.5, 1.], "outer_boundary_0p5kpc": [11.5, 12.]}
    return {name: [region_record(work, bounds, until) for until in (20., 50., 100., 200., 300.)]
            for name, bounds in regions.items()}


def run():
    names = kernels()
    pairs = [load_pair(names[index], names[index+1]) for index in range(2)]
    report = {"status": "completed_common_node_three_grid_diagnostic", "nodes": [129, 257, 513],
              "common_nodes": 129, "cases": {name: case_records(pairs, name) for name in PATTERNS},
              "summary_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "Both differences use exactly the same 129 physical nodes and saved times, with no interpolation or phase alignment. The RMS norm uses the positive SBP(4,2) weights on that common grid, restricted and normalized within each region. Maxima include all saved times through each horizon. Common-node norms do not detect fine-grid structure between those 129 nodes. These empirical orders can be negative or nonasymptotic; three grids do not prove an asymptotic rate. The original pairwise 2%/0.02km/s gates remain separate and unchanged.",
              "physical_hypothesis_validated": False}
    (OUTPUT/"three_grid_refinement.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report["status"], flush=True)
    return report


if __name__ == "__main__":
    run()
