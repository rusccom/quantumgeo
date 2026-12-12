"""Compare physical response amplitudes, not just algebraic residuals."""
import json
import sys
import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_response_check.config import OUTPUT
from ngc2403_response_check.reporting import write_json


def sampled_case(name, radius):
    table = np.genfromtxt(OUTPUT/("analytic_coupling_"+name+".csv"), names=True, delimiter=",")
    return {key: CubicSpline(table["radius_physical_kpc"], table[key+"_real"]+1j*table[key+"_imag"])(radius)
            for key in ("U", "V", "S")}


def domain_comparison(names, domain):
    radius = np.linspace(*domain, 4001)
    first, second = [sampled_case(name, radius) for name in names]
    difference = {key: float(np.max(abs(first[key]-second[key]))) for key in first}
    peaks = {name: float(np.max(abs(values["S"]))) for name, values in zip(names, (first, second))}
    relative = difference["S"]/max(peaks[names[1]], 1e-12)
    return {"domain_kpc": domain, "max_complex_amplitude_change": difference, "max_density_fraction": peaks,
            "density_change_over_refined_peak": relative,
            "within_selected_targets": bool(max(difference["U"], difference["V"]) < .05 and relative < .01)}


def compare(names):
    reports = {name: json.loads((OUTPUT/("analytic_coupling_"+name+".json")).read_text(encoding="utf-8")) for name in names}
    if not all(report["linear_system_converged"] for report in reports.values()):
        raise ValueError("An algebraic solve failed; amplitude refinement cannot be accepted")
    output = []
    for first, second in zip(names[:-1], names[1:]):
        output.append({"from": first, "to": second, "selected": domain_comparison((first, second), [2., 4.5]),
                       "whole": domain_comparison((first, second), [.5, 12.])})
    return {"cases": names, "pairs": output, "final_selected_comparison_pass": output[-1]["selected"]["within_selected_targets"],
            "targets": {"velocity_amplitude_change_kms": .05, "density_change_over_refined_peak": .01},
            "scope": "Resolution diagnostics for the formal stellar-strength0.05 linear response; physical validity is separate. No eigenmode stability or observational fit is established."}


if __name__ == "__main__":
    result = compare(sys.argv[1:])
    write_json("analytic_coupling_convergence.json", result)
    print(json.dumps(result, indent=2))
