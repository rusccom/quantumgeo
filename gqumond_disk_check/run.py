"""Reproduce three real-disk comparisons and numerical/geometry sensitivity checks."""
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from gqumond_disk_check.data_loader import GALAXIES
from gqumond_disk_check.disk_model import baseline_component_check, build_model
from gqumond_disk_check.evaluation import fit_mass_to_light, model_data, predict
from gqumond_disk_check.scans import comparison_summary, default_settings, geometry_scan, resolution_scan
from gqumond_screening_check.parameters import load_parameters

OUTPUT = Path(__file__).parent / "results"


def json_default(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=json_default), encoding="utf-8")


def solar_parameters():
    old = load_parameters()
    return {"a0": old["a0_m_s2"] * old["parsec_m"] * 1000 / 1e6, "ell": 0.0001,
            "a0_m_s2": old["a0_m_s2"], "ell_pc": 0.1,
            "distance_inclination": "Fixed to adopted SPARC values", "galaxy_external_field": "Isolated boundary condition"}


def calculate_galaxy(name, parameters):
    print("Solving " + name, flush=True)
    data = model_data(name)
    model = build_model(data, default_settings())
    fit = fit_mass_to_light(model, data, parameters)
    result = {"name": name, "metadata": data["metadata"], "observations": data["observations"],
              "components": baseline_component_check(model, data),
              "fixed": predict(model, data, parameters, 0.5), "fit": fit}
    del model
    result["convergence"] = resolution_scan(data, parameters, fit["mass_to_light"])
    result["sensitivity"] = geometry_scan(data, parameters, fit["mass_to_light"])
    result["summary"] = comparison_summary(result)
    save_json(OUTPUT / (name + ".json"), result)
    print(json.dumps({"name": name, "summary": result["summary"], "fit": fit["screened_statistics"]}), flush=True)
    return result


def write_curves(galaxies):
    keys = ["galaxy", "radius_kpc", "observed_km_s", "sigma_km_s", "qumond_km_s", "screened_km_s", "delta_mm_s"]
    with (OUTPUT / "rotation_curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        for result in galaxies:
            write_galaxy_rows(writer, result)


def write_galaxy_rows(writer, result):
    observed, fit = result["observations"], result["fit"]
    columns = [observed["radius_kpc"], observed["velocity_kms"], observed["error_kms"],
               fit["qumond_km_s"], fit["screened_km_s"], fit["delta_km_s"] * 1e6]
    writer.writerows([result["name"], *values] for values in zip(*columns))


def main():
    OUTPUT.mkdir(exist_ok=True)
    parameters = solar_parameters()
    galaxies = [calculate_galaxy(name, parameters) for name in GALAXIES]
    scope = json.loads((Path(__file__).parent / "data/calculation_scope.json").read_text(encoding="utf-8"))
    result = {"parameters": parameters, "settings": default_settings(), "galaxies": galaxies, "scope": scope}
    save_json(OUTPUT / "results.json", result)
    write_curves(galaxies)
    from gqumond_disk_check.plot_results import make_figure
    make_figure(result, OUTPUT / "disk_rotation_comparison.png")


if __name__ == "__main__":
    main()
