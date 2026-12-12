"""Matched positions and the explicitly fixed mass-model geometry."""
import hashlib
import json
from pathlib import Path

import numpy as np

from gqumond_kinematics_check.map_loader import default_geometry
from gqumond_kinematics_check.ring_geometry import disk_coordinates
from gqumond_kinematics_check.theory_projection import galaxy_fit
from ngc2403_forward_check.control import sample_weights
from ngc2403_forward_check.inputs import load_context

OUTPUT = Path(__file__).parent / "results"


def context():
    result = load_context()
    sky = {key: result["sky"][key][result["indices"]] for key in ("east", "north")}
    nominal = disk_coordinates(sky, default_geometry())
    fitted = disk_coordinates(sky, result["theory"])
    sine = np.sin(np.deg2rad(result["theory"]["inclination_deg"]))
    return result | {"radius": fitted["radius"] * 3.16e3 / 206264.80624709636,
                     "theta": fitted["theta"], "sin_i": sine, "weight": sample_weights(result),
                     "nominal_theta": nominal["theta"]}


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = ["gqumond_kinematics_check/results/spectral_profile_check.npz",
             "gqumond_disk_check/results/nuisance_fit.json"]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}


def fixed_parameters():
    root = Path(__file__).resolve().parents[1]
    saved = json.loads((root / "gqumond_disk_check/results/nuisance_fit.json").read_text())
    return galaxy_fit()["parameters"] | {"a0_m_s2": saved["final"]["values"][0] * 1e-10, "ell_pc": .1,
                                        "nominal_distance_mpc": 3.16,
                                        "radius_convention": "Nominal angular kpc; physical radius is nominal radius times d."}


def phases():
    return np.unique(np.r_[np.arange(0., 180., 5.), .1, .5, 1., 89., 89.5, 89.9, 90.1, 179.9])


def scope():
    return {"source": "https://arxiv.org/html/astro-ph/0703688", "source_equation": 5,
            "supporting_source": "https://arxiv.org/html/0912.5493",
            "equation": "vlos=vsys+sin(i)[Vt*cos(theta)-V2t*cos(2*(theta-phi))*cos(theta)-V2r*sin(2*(theta-phi))*sin(theta)]",
            "fixed": "Saved final GQUMOND circular curve, distance, mass distribution, inclination, PA and systemic speed; same783 Gaussian peak positions.",
            "profiles": "Six cubic B-spline coefficients per component, C2 inside the data interval; constant endpoint continuation for beam nodes outside it.",
            "bounds": "Component coefficient caps5,10,20km/s imply profile caps by nonnegative partition of unity; sensitivity choices, not measured priors.",
            "phase": "One shared disk-plane phase; signed amplitudes make phi and phi+90deg equivalent. No photometric bar angle supplied.",
            "harmonics": "c1=Vt-(V2t+V2r)*cos(2phi)/2; s1=-(V2t+V2r)*sin(2phi)/2; c3=-(V2t-V2r)*cos(2phi)/2; s3=-(V2t-V2r)*sin(2phi)/2",
            "degeneracy": "At phi0 or90deg, equal V2t,V2r changes c1 without c3. The augmented free-circular-plus-flow design loses rank; fixed gravity is not identified.",
            "statistics": "Sector-balanced descriptive velocity RSS/RMS; not independent-pixel chi2 or significance. Four90deg heldout nominal disk-azimuth sectors, each separated from training by one15deg sector on both sides; predictive diagnostics, not independent datasets. Phases and coefficients use only training velocities after excluding the gap.",
            "beam": "Optional linear brightness-weighted centroid operator; Gaussian observed peaks are not centroids. No new cube validation is claimed.",
            "dynamics": "Kinematic existence calculation only. Mean tangential streaming is fixed to the gravity curve by assumption; no potential perturbation, gas response, pattern speed, stability or continuity solution is derived.",
            "context7": "Unavailable; official SciPy BSpline and lsq_linear documentation consulted."}
