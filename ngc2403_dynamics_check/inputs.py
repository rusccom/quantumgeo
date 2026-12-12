"""Immutable saved kinematics and explicitly conditional radial HI guides."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, make_smoothing_spline

from gqumond_disk_check.inclination_profiles import direct_profile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results"


def load_inputs():
    names = ["ngc2403_bisymmetric_check/results/results.json", "ngc2403_bisymmetric_check/results/beam_results.json"]
    point, beam = [json.loads((ROOT / name).read_text()) for name in names]
    sources = names + ["gqumond_disk_check/data/NGC_2403_NA_MOM0_THINGS.FITS",
                       "gqumond_disk_check/inclination_profiles.py", "gqumond_disk_check/map_profiles.py"]
    solutions = {"point_cap" + cap: point["point"]["solutions"][cap] for cap in ("5", "10")}
    solutions.update({"beam_cap" + cap: beam["centroid_solutions"]["solutions"][cap] for cap in ("5", "10")})
    return {"parameters": point["fixed_parameters"], "theory": point["geometry"], "solutions": solutions,
            "source_hashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}}


def make_profile(data, solution, smoothing=.01):
    distance = data["parameters"]["d"]
    theory = data["theory"]
    radius = np.asarray(theory["radius"]) * distance
    speed = np.asarray(theory["amplitude"]) / np.sin(np.deg2rad(theory["inclination_deg"]))
    tangential, radial = np.asarray(solution["coefficients_kms"]).reshape(2, -1)
    knots = np.asarray(solution["radial_knots"]) * distance
    return {"V": make_smoothing_spline(radius, speed, lam=smoothing),
            "T": BSpline(knots, tangential, 3, extrapolate=False),
            "A": BSpline(knots, radial, 3, extrapolate=False), "phase": np.deg2rad(solution["phase_deg"]),
            "distance_ratio": distance, "velocity_smoothing_lambda_kpc3": smoothing,
            "original_radius_physical_kpc": radius, "original_speed_kms": speed}


def make_guide(data, inclination=None, smoothing=.01):
    angle = data["parameters"]["inclination"] if inclination is None else inclination
    source = direct_profile("NGC2403", angle)
    keep = source["hi_msun_pc2"] > .05
    radius = source["radius_kpc"][keep] * data["parameters"]["d"]
    surface = source["hi_msun_pc2"][keep] * data["parameters"]["hi"]
    return {"log_surface": make_smoothing_spline(radius, np.log(surface), lam=smoothing),
            "inclination_deg": angle, "smoothing_lambda_kpc3": smoothing,
            "source": "direct_profile HI annular guide; conditional axisymmetric tracer profile",
            "radius_physical_kpc": radius, "surface_msun_pc2": surface}


def interpolation_record(profile):
    radius = np.linspace(2.3, 4., 1001) * profile["distance_ratio"]
    linear = np.interp(radius, profile["original_radius_physical_kpc"], profile["original_speed_kms"])
    difference = profile["V"](radius) - linear
    return {"lambda_kpc3": profile["velocity_smoothing_lambda_kpc3"],
            "rms_change_from_saved_linear_interpolation_kms": float(np.sqrt(np.mean(difference**2))),
            "max_abs_change_from_saved_linear_interpolation_kms": float(np.max(np.abs(difference)))}
