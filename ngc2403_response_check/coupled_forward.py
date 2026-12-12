"""Observe the verified weak self-gravitating candidate, without replacing it."""
import hashlib
import json
import numpy as np

from ngc2403_forward_check.inputs import load_context
from ngc2403_gravity_response import load_source
from ngc2403_gravity_response.inputs import SOURCE
from ngc2403_noise_check import estimate_noise
from ngc2403_noise_check.inputs import noise_inputs
from ngc2403_response_check.background import make_background
from ngc2403_response_check.config import BASE, OUTPUT
from ngc2403_response_check.forward_run import quadrature_checks, render_case
from ngc2403_response_check.observations import compare_prediction
from ngc2403_response_check.reporting import save_solution, write_json
from ngc2403_response_check.solver import solve_response


def load_candidate():
    report = json.loads((OUTPUT/"resolved_coupling.json").read_text(encoding="utf-8"))
    resolution = json.loads((OUTPUT/"resolved_numerics.json").read_text(encoding="utf-8"))
    if not resolution["weak_control_pass"] or not report["weak"]["passes_full_verification"]:
        raise ValueError("The final weak control requires spatial convergence and full-action checks")
    if report["source_sha256"] != hashlib.sha256((SOURCE/"source_profiles.csv").read_bytes()).hexdigest():
        raise ValueError("The source has changed since the coupled calculation")
    source = load_source()
    with np.load(OUTPUT/"resolved_weak_candidate.npz") as saved:
        source.update(star_surface2_msun_pc2=saved["star2"], gas_surface2_msun_pc2=saved["gas2"])
        field = {key: saved["linear_"+key] for key in ("radius_kpc", "g0_kms2_kpc", "phi2_kms2")}
    solved = solve_response(make_background(source, field, BASE), BASE)
    return source, solved, report


def execute():
    source, solved, coupling = load_candidate()
    context = load_context()
    noise = estimate_noise(context)
    context["noise_jy_beam"] = noise["noise_jy_beam"]
    rendered = render_case(context, source, solved, "resolved_weak_control")
    comparison, arrays = compare_prediction(context, rendered["profiles"], noise_inputs(context)["normalized"], noise)
    np.savez_compressed(OUTPUT/"resolved_weak_control_comparison.npz", **arrays)
    save_solution("resolved_weak_control", solved)
    report = {"stellar_m2_strength": coupling["weak_stellar_m2_strength"], "forward": rendered["diagnostics"], "comparison": comparison,
              "formal_linear_relative_density_residual": coupling["formal_linear_density_residual"]["relative_max_density_residual"],
              "full_action_density_closure": coupling["weak"]["full_density_closure"],
              "scope": "Numerically verified artificial strength0.005 linear control. Full-action residual and closure checks passed their stated tolerances. This does not establish a nonlinear Euler solution, boundary independence, dynamical stability or a measured-strength galaxy fit."}
    write_json("resolved_weak_control.json", report)
    report["quadrature"] = quadrature_checks(context, source, solved, rendered["profiles"])
    return report


if __name__ == "__main__":
    write_json("resolved_weak_control.json", execute())
