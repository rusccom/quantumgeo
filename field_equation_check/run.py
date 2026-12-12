"""Compute symbolic identities and the curl counterexample: python -B field_equation_check/run.py."""
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import sympy as sp
from curl_calculation import analytic_example, circulation_convergence
from solar_system_check.inputs import calibrate, load_orbits
from symbolic_derivation import aqual_action, clausius_relations, external_response, normalization_scan


def model_inputs():
    calibration, orbits = calibrate(), load_orbits()
    previous = json.loads((ROOT / "qumond_efe_check/data/sources.json").read_text(encoding="utf-8"))
    a0 = calibration["full_t"]["scale_m_s2"]
    ge = previous["external_field"]["mean_m_s2"]
    r_mond = (orbits["solar_gm_m3_s2"] / a0) ** 0.5
    return {"a0_m_s2": a0, "g_external_m_s2": ge, "eta": ge / a0,
            "solar_mond_radius_au": r_mond / orbits["au_m"],
            "calibration_status": "Reuse current raw SPARC fit, not a posterior or full AQUAL disk fit."}


def provenance():
    files = [HERE / "data/sources.json", ROOT / "dm_paper/paper/main.tex",
             ROOT / "Этапы/Первый этап.md", ROOT / "Этапы/План — тёмная материя.md",
             ROOT / "Этапы/План — тёмная материя, полное закрытие.md"]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}


def assemble():
    parameters = model_inputs()
    curl = analytic_example()
    sources = json.loads((HERE / "data/sources.json").read_text(encoding="utf-8"))
    return {"parameters": parameters, "clausius": clausius_relations(), "aqual": aqual_action(),
            "external_response": external_response(parameters["eta"]), "curl_example": curl,
            "circulation_convergence": circulation_convergence(curl["curl_boosted"][2]),
            "normalization_scan": normalization_scan(), "sources": sources,
            "input_sha256": provenance(),
            "runtime": {"python": platform.python_version(), "sympy": sp.__version__}}


def write_csv(output, name, rows):
    with (output / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(results):
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    (output / "results.json").write_text(text + "\n", encoding="utf-8")
    write_csv(output, "normalization_scan.csv", results["normalization_scan"])
    write_csv(output, "circulation_convergence.csv", results["circulation_convergence"])


if __name__ == "__main__":
    result = assemble()
    save(result)
    print(json.dumps({key: result[key] for key in ("clausius", "aqual", "external_response", "curl_example")}, indent=2))
