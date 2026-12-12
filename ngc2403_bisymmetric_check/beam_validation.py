"""Conditional centroid-heldout predictions and spatial quadrature comparison."""
import numpy as np

from ngc2403_bisymmetric_check.beam_projection import evaluate
from ngc2403_bisymmetric_check.diagnostics import ring_comparison
from ngc2403_bisymmetric_check.fitting import augmented_rank, fit_phase, free_circular, residual_metrics
from ngc2403_bisymmetric_check.folds import fold_diagnostics, fold_masks
from ngc2403_bisymmetric_check.model import baseline_velocity
from ngc2403_forward_check.emission import emission_stamps


def heldout_fold(data, operator, fold):
    train, test = fold_masks(data, fold["fold"])
    predictions = {"fixed_circular": baseline_velocity(operator[0], data),
                   "free_circular": free_circular(data, operator, train)["prediction"]}
    for cap in (5., 10., 20.):
        label = "bisymmetric_cap" + str(int(cap))
        phase = fold["training_selected_phase_deg"][label]
        predictions[label] = fit_phase(data, operator, phase, {"cap": cap, "mask": train})["prediction"]
    return {"fold": fold["fold"], "heldout_weight": float(data["weight"][test].sum()),
            "metrics": {label: residual_metrics(values, data, test) for label, values in predictions.items()},
            **fold_diagnostics(data, train, test)}


def centroid_cv(data, operator, point_cv):
    folds = [heldout_fold(data, operator, fold) for fold in point_cv["folds"]]
    weight = sum(fold["heldout_weight"] for fold in folds)
    aggregate = {label: float(np.sqrt(sum(fold["metrics"][label]["weighted_rss"] for fold in folds) / weight))
                 for label in folds[0]["metrics"]}
    return {"definition": "Centroid operator against observed Gaussian peaks. Four nominal quadrants with one15deg gap on each side; each fold uses phase selected on its point-projection training set after excluding the gap, then refits coefficients with beam centroids using that same training set only.",
            "folds": folds, "aggregate_heldout_weighted_rms_kms": aggregate}


def quadrature(data, prepared, solution, coarse):
    fine_stamps = emission_stamps(data, prepared["latent"], sampling=2)
    fine = evaluate(data, fine_stamps, solution)
    rows = ring_comparison(data, {"coarse": coarse["gaussian"], "fine": fine["gaussian"]})
    ring_delta = max(abs(row["coarse_minus_observed_c1_kms"] - row["fine_minus_observed_c1_kms"]) for row in rows)
    return {"case": "Beam-centroid-refitted cap10; coefficients and phase fixed during quadrature change.",
            "max_abs_gaussian_delta_kms": float(np.max(np.abs(coarse["gaussian"] - fine["gaussian"]))),
            "max_abs_ring_c1_delta_kms": float(ring_delta), "fine_metrics": fine["metrics"],
            "coarse_stencil_size": prepared["stamps"]["stencil_size"], "fine_stencil_size": fine_stamps["stencil_size"]}


def beam_ranks(data, operator, solutions):
    phases = [0., .1, 45., 90.] + [solution["phase_deg"] for solution in solutions.values()]
    return {str(phase): augmented_rank(data, operator, phase) for phase in phases}
