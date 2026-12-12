"""Global pattern-speed necessary condition, without fitting a potential."""
import numpy as np

from ngc2403_dynamics_check.fields import dynamics, velocity_jet
from ngc2403_dynamics_check.metrics import describe, pattern_minimum, rms


def calculate(profile, density, mesh):
    jet = velocity_jet(mesh["radius"], mesh["theta"], profile)
    gradient = density["log_surface"](mesh["radius"], nu=1)
    pattern = pattern_minimum(jet, mesh)
    omega = pattern["omega_p_kms_kpc"]
    summaries = {str(cs): describe(dynamics(jet, omega, gradient, cs), jet, mesh) for cs in (8., 10., 12.)}
    summary = {"pattern_minimum": pattern, "sound_speed_cases": summaries,
               "inertially_stationary_cs10": describe(dynamics(jet, 0., gradient, 10.), jet, mesh),
               "grid": {key: mesh[key] for key in ("resolution", "nominal_bounds_kpc")},
               "physical_radius_bounds_kpc": [float(mesh["radius"].min()), float(mesh["radius"].max())]}
    return {"summary": summary, "jet": jet, "field": dynamics(jet, omega, gradient, 10.), "mesh": mesh}


def pattern_scan(label, bundle):
    jet, mesh = bundle["jet"], bundle["mesh"]
    zero = dynamics(jet, 0., 0., 0.)["curl"]
    return [{"case": label, "omega_p_kms_kpc": float(omega),
             "normalized_curl_rms": rms((zero - omega * jet["omega_theta"]) / jet["curl_scale"], mesh)}
            for omega in np.linspace(-50., 100., 151)]


def radial_rows(label, bundle):
    field, jet = bundle["field"], bundle["jet"]
    local_zero = dynamics(jet, 0., 0., 0.)["curl"]
    denominator = np.sum(jet["omega_theta"]**2, axis=1)
    local = np.divide(np.sum(local_zero * jet["omega_theta"], axis=1), denominator,
                      out=np.full(len(denominator), np.nan), where=denominator > 1e-20)
    values = {"radius_physical_kpc": jet["R"].ravel(), "Vc_kms": jet["V"].ravel(),
              "curl_rms_kms2_kpc2": np.sqrt(np.mean(field["curl"]**2, axis=1)),
              "normalized_curl_rms": np.sqrt(np.mean((field["curl"] / jet["curl_scale"])**2, axis=1)),
              "continuity_rms_kms_kpc": np.sqrt(np.mean(field["continuity_per_density"]**2, axis=1)),
              "required_gR_mean_kms2_kpc": np.mean(field["g_R"], axis=1),
              "required_gphi_rms_kms2_kpc": np.sqrt(np.mean(field["g_phi"]**2, axis=1)),
              "local_omega_min_kms_kpc": local}
    return [{"case": label, **{key: value[index] for key, value in values.items()}} for index in range(len(local))]
