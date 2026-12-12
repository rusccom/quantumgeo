"""Matched HI predictions for explicitly artificial, physically positive controls."""
import time
import numpy as np

from ngc2403_forward_check.inputs import load_context
from ngc2403_forward_check.spectra import extract_models
from ngc2403_gravity_response import load_source
from ngc2403_noise_check import estimate_noise
from ngc2403_noise_check.inputs import noise_inputs
from ngc2403_response_check.background import make_background
from ngc2403_response_check.config import BASE, OUTPUT
from ngc2403_response_check.experiments import scaled_source
from ngc2403_response_check.forward import render_response
from ngc2403_response_check.observations import compare_prediction
from ngc2403_response_check.reporting import write_json
from ngc2403_response_check.solver import solve_response


def saved_control(source, strength):
    name = "strength_"+str(strength).replace(".", "p")
    with np.load(OUTPUT/(name+"_potential.npz")) as saved:
        field = dict(saved)
    selected = scaled_source(source, strength)
    solved = solve_response(make_background(selected, field, BASE), BASE)
    return selected, solved


def render_case(context, source, solved, name):
    started = time.perf_counter()
    print("Rendering", name, flush=True)
    rendered = render_response(context, source, solved)
    np.savez_compressed(OUTPUT/(name+"_spectra.npz"), profiles=rendered["profiles"])
    rendered["diagnostics"]["runtime_seconds"] = time.perf_counter()-started
    print("Rendered", name, rendered["diagnostics"]["runtime_seconds"], flush=True)
    return rendered


def difference_report(context, first, second):
    a, b = (extract_models(context, values)["gaussian"] for values in (first, second))
    return {"samples": len(a), "max_gaussian_velocity_change_kms": float(np.max(abs(a-b))),
            "rms_gaussian_velocity_change_kms": float(np.sqrt(np.mean((a-b)**2))),
            "max_profile_change_original_noise_units": float(np.max(abs(first-second))),
            "relative_profile_l2_change": float(np.linalg.norm(first-second)/np.linalg.norm(second))}


def quadrature_checks(context, source, solved, native):
    indices = np.unique(np.rint(np.linspace(0, len(context["indices"])-1, 32)).astype(int))
    checks = {}
    for name, options in {"vertical24_to48": {"vertical_nodes": 48}, "hermite17_to_halfpixel": {"beam_quadrature": "pixels", "beam_sampling": 2}}.items():
        print("Quadrature", name, flush=True)
        rendered = render_response(context, source, solved, options | {"indices": indices})
        checks[name] = difference_report(context, native[indices], rendered["profiles"]) | {"forward": rendered["diagnostics"]}
    return {"indices_of_selected783": indices.tolist(), "checks": checks,
            "scope": "Deterministic32-sightline quadrature sensitivity, not a guaranteed maximum over all783."}


def run_case(inputs, source, strength):
    context, noise, observed = inputs
    selected, solved = saved_control(source, strength)
    name = "axisymmetric_control" if strength == 0 else "weak_cowling_control"
    rendered = render_case(context, selected, solved, name)
    comparison, arrays = compare_prediction(context, rendered["profiles"], observed, noise)
    np.savez_compressed(OUTPUT/(name+"_comparison.npz"), **arrays)
    report = {"stellar_m2_strength": strength, "scope": "Artificial controlled source; gas gravity perturbation frozen. This is not the measured-strength self-consistent NGC2403 hypothesis.",
              "forward": rendered["diagnostics"], "comparison": comparison}
    write_json(name+".json", report)
    if strength > 0:
        report["quadrature"] = quadrature_checks(context, selected, solved, rendered["profiles"])
        write_json(name+".json", report)
    return report


def main():
    context, source = load_context(), load_source()
    noise = estimate_noise(context)
    context["noise_jy_beam"] = noise["noise_jy_beam"]
    inputs = context, noise, noise_inputs(context)["normalized"]
    reports = {str(strength): run_case(inputs, source, strength) for strength in (0., .05)}
    write_json("forward_summary.json", reports)
    print("Saved physical HI forward controls", flush=True)


if __name__ == "__main__":
    main()
