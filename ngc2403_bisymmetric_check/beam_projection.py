"""Once-convolved line mixtures evaluated by the original Gaussian peak estimator."""
import numpy as np

from ngc2403_bisymmetric_check.diagnostics import ring_comparison, ring_summary
from ngc2403_bisymmetric_check.fitting import amplitude_record, fit_phase, free_circular, residual_metrics
from ngc2403_bisymmetric_check.model import circular_speed, perturbation, radial_basis
from ngc2403_bisymmetric_check.reporting import write_csv
from ngc2403_forward_check.emission import emission_stamps, latent_images
from ngc2403_forward_check.spectra import extract_models, projected_spectra


def prepare(data):
    latent = latent_images(data["region"], (30,))[30]
    stamps = emission_stamps(data, latent["image"])
    return {"stamps": stamps, "latent": latent["image"],
            "reconvolved_brightness_relative_rms": latent["relative_image_rms"]}


def refit(data, operator, point):
    solutions = {cap: fit_phase(data, operator, solution["phase_deg"], {"cap": float(cap)})
                 for cap, solution in point["solutions"].items()}
    for solution in solutions.values():
        solution["amplitudes"] = amplitude_record(solution, data)
    return {"solutions": solutions, "free_circular": free_circular(data, operator)}


def velocity_centers(data, spatial, solution=None):
    radius, theta = spatial["radius"], spatial["theta"]
    if solution is not None and "phase_deg" not in solution:
        speed = radial_basis(radius, np.asarray(solution["radial_knots"])) @ np.asarray(solution["coefficients_kms"])
    else:
        speed = circular_speed(radius, data)
    angular = speed * np.cos(theta)
    if solution is not None and "phase_deg" in solution:
        angular += perturbation(radius, theta, solution)
    return data["theory"]["systemic_kms"] + data["sin_i"] * angular


def evaluate(data, stamps, solution=None):
    centers = velocity_centers(data, stamps, solution)
    profiles, centroid = projected_spectra(data, centers, stamps["weight"], {"width_kms": 10.})
    extracted = extract_models(data, profiles)
    return extracted | {"centroid": centroid, "metrics": residual_metrics(extracted["gaussian"], data),
                        "max_abs_gaussian_minus_centroid_kms": float(np.max(np.abs(extracted["gaussian"] - centroid)))}


def evaluate_set(data, stamps, record):
    fits = {"fixed_circular": None, "free_circular": record["free_circular"]}
    fits.update({"bisymmetric_cap" + cap: solution for cap, solution in record["solutions"].items()})
    output = {}
    for label, solution in fits.items():
        output[label] = evaluate(data, stamps, solution)
        print("Beam Gaussian", label, output[label]["metrics"]["weighted_rms_kms"], flush=True)
    return output


def summarize(data, evaluated, prefix):
    predictions = {label: row["gaussian"] for label, row in evaluated.items()}
    rings = ring_comparison(data, predictions)
    write_csv(prefix + "_rings.csv", rings)
    rows = [{"sample_index": int(data["indices"][index]),
             **{label + "_gaussian_kms": fit["gaussian"][index] for label, fit in evaluated.items()},
             **{label + "_centroid_kms": fit["centroid"][index] for label, fit in evaluated.items()}}
            for index in range(len(data["indices"]))]
    write_csv(prefix + "_predictions.csv", rows)
    return {"evaluations": evaluated, "rings": ring_summary(rings)}
