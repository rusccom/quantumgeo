"""Phase search and angular blocked prediction with fully refitted training data."""
import numpy as np

from ngc2403_bisymmetric_check.fitting import amplitude_record, augmented_rank, fit_phase, free_circular, residual_metrics
from ngc2403_bisymmetric_check.inputs import phases
from ngc2403_bisymmetric_check.folds import fold_diagnostics, fold_masks
from ngc2403_bisymmetric_check.model import baseline_velocity


def search(context, operator, cap, mask=None):
    options = {"cap": cap} if mask is None else {"cap": cap, "mask": mask}
    fits = [fit_phase(context, operator, phase, options) for phase in phases()]
    best = min(fits, key=lambda fit: fit["metrics"]["weighted_rss"])
    fine = np.unique((best["phase_deg"] + np.arange(-4.75, 5., .25)) % 180)
    fits.extend(fit_phase(context, operator, phase, options) for phase in fine)
    best = min(fits, key=lambda fit: fit["metrics"]["weighted_rss"])
    return best, fits


def complete_scan(context, operator, caps=(5., 10., 20.)):
    output, rows = {}, []
    for cap in caps:
        best, fits = search(context, operator, cap)
        output[str(int(cap))] = best | {"amplitudes": amplitude_record(best, context)}
        for fit in fits:
            rank = augmented_rank(context, operator, fit["phase_deg"])
            rows.append({"cap_kms": cap, "phase_deg": fit["phase_deg"], **fit["metrics"],
                         "fixed_rank": fit["fixed_gravity_design"]["rank"],
                         "augmented_rank": rank["rank"], "augmented_condition": rank["condition_number"],
                         "augmented_min_over_max_singular": rank["smallest_over_largest"]})
    return output, rows


def fold_result(context, operator, fold, caps):
    train, test = fold_masks(context, fold)
    predictions = {"fixed_circular": baseline_velocity(operator[0], context),
                   "free_circular": free_circular(context, operator, train)["prediction"]}
    phases_selected = {}
    for cap in caps:
        best, unused = search(context, operator, cap, train)
        label = "bisymmetric_cap" + str(int(cap))
        predictions[label] = best["prediction"]
        phases_selected[label] = best["phase_deg"]
    metrics = {label: residual_metrics(prediction, context, test) for label, prediction in predictions.items()}
    return {"fold": fold, "heldout": metrics, "training_selected_phase_deg": phases_selected,
            "heldout_weight": float(context["weight"][test].sum()), **fold_diagnostics(context, train, test)}


def blocked_cv(context, operator, caps=(5., 10., 20.)):
    folds = [fold_result(context, operator, fold, caps) for fold in range(4)]
    labels = folds[0]["heldout"]
    total = sum(fold["heldout_weight"] for fold in folds)
    aggregate = {label: float(np.sqrt(sum(fold["heldout"][label]["weighted_rss"] for fold in folds) / total))
                 for label in labels}
    return {"definition": "Four nominal disk-azimuth quadrants; one15deg sector gap on each side. Coefficients and phase selected using training velocities only after excluding the gap.",
            "folds": folds, "aggregate_heldout_weighted_rms_kms": aggregate}
