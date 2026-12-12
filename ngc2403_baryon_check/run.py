"""Run with python -m ngc2403_baryon_check.run; writes only this feature's results."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json
import numpy as np

from gqumond_disk_check.evaluation import model_data
from ngc2403_baryon_check.config import NAME, OUTPUT, grids, saved_fit, source_record
from ngc2403_baryon_check.diagnostics import baseline_reproduction, gas_audit, interpretation, variant_summary
from ngc2403_baryon_check.export import save_figure, write_components, write_curves, write_json
from ngc2403_baryon_check.fields import evaluate_component, field_context
from ngc2403_baryon_check.profiles import profile_variants


def calculate_grid(data, fit, specification, variants):
    label, settings, samples = specification
    context = field_context(data, fit, settings)
    rows = {}
    for name, component in variants.items():
        rows[name] = evaluate_component(component, context, samples)
        print(json.dumps({"grid": label, "variant": name, "luminosity_lsun": rows[name]["luminosity_lsun"]}), flush=True)
    return rows, gas_audit(data, context)


def calculate(data, fit, variants, samples):
    runs, gas = {}, {}
    for label, settings in grids().items():
        runs[label], gas[label] = calculate_grid(data, fit, (label, settings, samples), variants)
    return runs, gas


def result_record(data, fit, profiles, calculations):
    variants, audit = profiles
    samples, runs, gas = calculations
    summaries = [variant_summary(name, runs, samples, data["observations"]) for name in variants]
    return {"galaxy": NAME, "sources": source_record(), "scope": interpretation(),
            "fixed_parameters": fit["parameters"] | {"a0_m_s2": fit["a0_m_s2"], "ell_pc": .1},
            "saved_fit_sha256": fit["input_sha256"], "profile_transfer": audit, "settings": grids(),
            "nominal_baseline_reproduction": baseline_reproduction(runs["nominal"]["baseline"], samples, fit),
            "gas": gas, "variants": summaries,
            "export_radius_nominal_kpc": [float(samples.min()), float(samples.max())],
            "all_inner_convergence_pass": all(row["convergence"]["inner_within_tolerance"] for row in summaries),
            "curve_convention": "radius_nominal_kpc = angular radius times D0=3.16 Mpc; velocity_nominal_kms=Vc(physical radius)*sin(i_fit)/sin(63deg). Physical radius is nominal*d; LOS amplitude is nominal velocity*sin(63deg)."}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data, fit = model_data(NAME), saved_fit()
    variants, audit = profile_variants(data["stars"])
    samples = np.unique(np.r_[np.geomspace(.01, 25, 701), data["observations"]["radius_kpc"]])
    runs, gas = calculate(data, fit, variants, samples)
    result = result_record(data, fit, (variants, audit), (samples, runs, gas))
    write_json("results.json", result)
    write_curves(samples, runs)
    write_components(data, runs)
    save_figure(variants, samples, runs, data["observations"])
    print(json.dumps({"output": str(OUTPUT), "convergence_pass": result["all_inner_convergence_pass"]}), flush=True)


if __name__ == "__main__":
    main()
