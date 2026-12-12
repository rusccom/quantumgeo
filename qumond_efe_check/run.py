"""Reproduce with: python -B qumond_efe_check/run.py"""
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from data_inputs import input_hashes, load_inputs
from evaluation import (comparison, field_scan, field_summaries, literature_benchmarks,
                        numerical_convergence, observations, scale_sensitivity)
from methodology import caveats, method
from plot_results import save_figure
from quadrupole import prediction

OUTPUT = Path(__file__).resolve().parent / "results"


def disk_acceleration(orbits, density):
    parsec_m = orbits["au_m"] * 648000 / np.pi
    return 2 * np.pi * orbits["solar_gm_m3_s2"] * density / parsec_m ** 2


def base_results(inputs):
    external = inputs["sources"]["external_field"]
    a0 = inputs["calibration"]["full_t"]["scale_m_s2"]
    gm, ge = inputs["orbits"]["solar_gm_m3_s2"], external["mean_m_s2"]
    density = external["galactic_disk_surface_density_msun_pc2"]
    vertical = disk_acceleration(inputs["orbits"], density)
    return {"calibration": inputs["calibration"], "solar_gm_m3_s2": gm,
            "nominal": prediction(a0, ge, gm),
            "nominal_disk": prediction(a0, ge, gm, {"vertical_newtonian_m_s2": vertical}),
            "disk_surface_density_msun_pc2": density,
            "field_scan": field_scan(a0, gm, external),
            "disk_field_scan": field_scan(a0, gm, external, vertical),
            "field_ranges": {"physical": external["primary_range_m_s2"],
                             "gaia_3sigma_stress": external["formal_3sigma_range_m_s2"]},
            "observations": observations(inputs["sources"])}


def add_evaluations(results, inputs):
    a0, ge = results["nominal"]["a0_m_s2"], results["nominal"]["g_external_m_s2"]
    gm = results["solar_gm_m3_s2"]
    scans = {"spherical_mapping": results["field_scan"], "disk_mapping": results["disk_field_scan"]}
    summaries = field_summaries(scans, results["field_ranges"])
    results["field_summaries"] = summaries
    limits = summaries["spherical_mapping"]["physical"]
    results["comparisons"] = [comparison(row, results["nominal"], limits)
                              for row in results["observations"]]
    results["convergence"] = numerical_convergence(a0, ge, gm)
    results["literature_benchmarks"] = literature_benchmarks(inputs["sources"], gm)
    results["scale_sensitivity"] = scale_sensitivity(a0, ge, gm)
    results["disk_relative_change_nominal"] = results["nominal_disk"]["Q2_s2"] / results["nominal"]["Q2_s2"] - 1
    return results


def assemble():
    inputs = load_inputs()
    results = add_evaluations(base_results(inputs), inputs)
    results.update({"sources": inputs["sources"], "method": method(), "caveats": caveats(),
                    "input_sha256": input_hashes(),
                    "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                                "scipy": scipy.__version__}})
    return results


def write_csv(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(results):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    (OUTPUT / "results.json").write_text(text + "\n", encoding="utf-8")
    names = ["field_scan", "disk_field_scan", "comparisons", "convergence",
             "literature_benchmarks", "scale_sensitivity"]
    for name in names:
        write_csv(name + ".csv", results[name])
    save_figure(results, OUTPUT)


def show(results):
    print(f"SPARC full-T a0 = {results['nominal']['a0_m_s2']:.9g} m/s^2")
    print(f"Q2 nominal = {results['nominal']['Q2_s2'] / 1e-27:.9f} x 1e-27 s^-2")
    print(f"Q2 disk mapping = {results['nominal_disk']['Q2_s2'] / 1e-27:.9f} x 1e-27 s^-2")
    print(json.dumps(results["field_summaries"], indent=2))
    print("Conditional full-T/QUMOND comparison; no new ephemeris or galaxy posterior fit.")
    print(f"Outputs: {OUTPUT}")


if __name__ == "__main__":
    result = assemble()
    save(result)
    show(result)
