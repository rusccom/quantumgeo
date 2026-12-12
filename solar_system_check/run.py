"""Run with python -B solar_system_check/run.py from the project root."""
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from comparison import compare, dt_scale_screening, load_observations
from inputs import calibrate, input_hashes, load_orbits
from integration import extrapolate, validate_orbit
from plot_results import save_figure
from precession import prediction

OUTPUT = Path(__file__).resolve().parent / "results"


def calculate(orbits, calibration):
    predictions, integrations, convergence = [], [], []
    for planet in orbits["planets"]:
        for model in ("dt", "full_t"):
            scale = calibration[model]["scale_m_s2"]
            predictions.append(prediction(planet, model, scale, orbits["century_s"]))
            rows = validate_orbit(planet, (model, scale))
            integrations.extend(rows)
            convergence.append(extrapolate(rows))
    return predictions, integrations, convergence


def caveats():
    return [
        "Assumes a universal instantaneous central force with no screening.",
        "Exact force-shape averaging is first order on a Keplerian orbit, not a full N-body ephemeris.",
        "No refit of initial conditions, solar GM, oblateness, asteroid masses or relativistic parameters.",
        "INPOP intervals are not Gaussian sigmas; EPM errors also depend on the ephemeris model.",
        "INPOP and EPM observations overlap and are not combined as independent likelihoods.",
        "Ratios to |center|+half-width are sensitivity comparisons, not significance or confidence bounds.",
        "Full T being small in this radial test does not establish Solar-system or full-theory viability.",
        "Modified inertia, external-field effects and any relativistic completion require separate predictions.",
        "SPARC scales are fitted values with no new planetary recalibration or uncertainty posterior.",
    ]


def method():
    return {
        "radial_anomaly": "delta_g > 0 is an additional inward solar acceleration",
        "gauss": "Delta_varpi = integral(delta_g(r)*r^2*cos(f), f=0..2pi)/(GM*e)",
        "orbit": "r = a*(1-e^2)/(1+e*cos(f)); n = sqrt(GM/a^3)",
        "rate": "dot_varpi = n*Delta_varpi/(2*pi)",
        "dt_asymptote": "dot_varpi = -A_D*sqrt(1-e^2)/(n*a)",
        "full_t_asymptote": "dot_varpi = -A_T^2*a*(4+e^2)*sqrt(1-e^2)/(4*GM*n)",
        "binet": "x=p/r; x''+x=1+boost*delta_g/g_N; next maximum of x is pericentre",
        "amplification": "boost*delta_g/g_N at r=a is 1e-5, 5e-6, 2.5e-6; not the orbital maximum",
        "extrapolation": "Divide Binet shift by boost; Richardson extrapolate linear-response limit",
        "dt_outcome": "Direct universal central-force interpretation far exceeds historical sensitivity envelopes",
        "full_t_outcome": "The isolated radial anomaly is below those envelopes; no claim of full-theory viability",
    }


def assemble():
    orbits, calibration = load_orbits(), calibrate()
    predictions, integrations, convergence = calculate(orbits, calibration)
    observations = load_observations()
    comparisons = compare(predictions, observations["observations"])
    return {"calibration": calibration, "orbits": orbits, "observations": observations,
            "predictions": predictions, "integrations": integrations,
            "convergence": convergence, "comparisons": comparisons,
            "dt_scale_screening": dt_scale_screening(comparisons, calibration["dt"]["scale_m_s2"]),
            "caveats": caveats(), "method": method(), "input_sha256": input_hashes(),
            "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__}}


def write_csv(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(results):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    (OUTPUT / "results.json").write_text(text + "\n", encoding="utf-8")
    write_csv("precessions.csv", results["predictions"])
    write_csv("observational_comparison.csv", results["comparisons"])
    write_csv("integration_convergence.csv", results["convergence"])
    save_figure(results, OUTPUT)


def show(results):
    print("Additional precession, mas per Julian century (negative = retrograde)")
    for row in results["predictions"]:
        print(f"{row['planet']:8} {row['model']:7} {row['precession_mas_cy']: .9g}")
    worst = max(row["relative_error"] for row in results["convergence"])
    print(f"Largest Binet / Gauss relative difference after extrapolation: {worst:.3g}")
    print("Historical sensitivity screening only; no significance or full ephemeris refit.")
    print(f"Outputs: {OUTPUT}")


if __name__ == "__main__":
    result = assemble()
    save(result)
    show(result)
