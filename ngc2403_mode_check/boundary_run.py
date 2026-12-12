"""Resolved self-gravity controls; no pattern or boundary fitted to velocities."""
import sys

from ngc2403_gravity_response import load_source
from ngc2403_mode_check.config import CASES, GRIDS, SCOPE, STRENGTH
from ngc2403_mode_check.reporting import save_profiles, summary_record, write_json
from ngc2403_response_check.coupling import solve_coupling
from ngc2403_response_check.experiments import scaled_source


def run_case(case, grid="primary"):
    source = scaled_source(load_source(), STRENGTH)
    options = {"gravity": GRIDS[grid], "relative_tolerance": 1e-5,
               "restart": 80, "cycles": 3, "seconds": 1200.}
    print("Solving", case, grid, flush=True)
    settings = CASES[case] | ({"tolerance": 1e-8} if grid == "bvp" or case == "contracted" else {})
    result = solve_coupling(source, settings, options)
    name = case+"_"+grid
    report = summary_record(result, case) | {"grid_case": grid, "stage_scope": SCOPE}
    write_json(name+".json", report)
    save_profiles(name, result)
    size = report.get("diagnostics", {}).get("whole_domain", {}).get("max_density_fraction")
    print(name, report["reason"], "max|S|", size, "seconds", result["runtime_seconds"], flush=True)
    return report


if __name__ == "__main__":
    cases = list(CASES) if len(sys.argv) < 2 else [sys.argv[1]]
    grid = sys.argv[2] if len(sys.argv) > 2 else "primary"
    for name in cases:
        run_case(name, grid)
