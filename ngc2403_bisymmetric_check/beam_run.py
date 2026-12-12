"""The exact shared forward estimator, with explicit point-fit versus beam-refit roles."""
import hashlib
from pathlib import Path

from ngc2403_bisymmetric_check.beam_projection import evaluate_set, prepare, refit, summarize
from ngc2403_bisymmetric_check.beam_validation import beam_ranks, centroid_cv, quadrature
from ngc2403_bisymmetric_check.reporting import write_json


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("gqumond_disk_check/data/NGC_2403_NA_MOM0_THINGS.FITS", "ngc2403_forward_check/emission.py",
             "ngc2403_forward_check/spectra.py", "gqumond_kinematics_check/spectral_profile_check.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def forward_check(data, point, point_cv):
    prepared = prepare(data)
    operator = (prepared["stamps"], point["free_circular"]["radial_knots"])
    centroid = refit(data, operator, point)
    point_evaluated = evaluate_set(data, prepared["stamps"], point)
    refit_evaluated = evaluate_set(data, prepared["stamps"], centroid)
    result = {"source_hashes": source_hashes(), "settings": {"width_kms": 10., "RL_iterations": 30, "sampling": 1},
              "scope": "Same783 selected sightlines, positive latent brightness convolved once, channel-integrated Gaussian emission and original Gaussian estimator. Conditional noiseless selected-spectrum comparison; no full-cube likelihood or noncircular potential/gas solution. Beam-centroid fits use observed Gaussian peaks as targets, then are evaluated by the exact shared spectral operator; they are not Gaussian-likelihood minima.",
              "brightness_relative_reconvolution_rms": prepared["reconvolved_brightness_relative_rms"],
              "point_solution_forward": summarize(data, point_evaluated, "point_beam"),
              "centroid_refit_forward": summarize(data, refit_evaluated, "refit_beam"), "centroid_solutions": centroid,
              "centroid_blocked_cv": centroid_cv(data, operator, point_cv),
              "augmented_rank": beam_ranks(data, operator, centroid["solutions"])}
    write_json("beam_checkpoint.json", result)
    result["quadrature"] = quadrature(data, prepared, centroid["solutions"]["10"], refit_evaluated["bisymmetric_cap10"])
    write_json("beam_results.json", result)
    return result
