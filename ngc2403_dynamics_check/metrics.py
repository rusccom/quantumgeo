"""Area-weighted residuals with explicit dynamical units and timescales."""
import numpy as np

KPC_PER_KMS_GYR = 3.0856775814913673e16 / (365.25 * 86400 * 1e9)


def grid(profile, resolution=(96, 128), bounds=(2.3, 4.)):
    edges = np.linspace(bounds[0], bounds[1], resolution[0] + 1) * profile["distance_ratio"]
    radius = .5 * (edges[:-1] + edges[1:])
    theta = 2 * np.pi * (np.arange(resolution[1]) + .5) / resolution[1]
    return {"radius": radius[:, None], "theta": theta[None, :], "weight": radius[:, None],
            "resolution": resolution, "nominal_bounds_kpc": bounds}


def mean(values, mesh):
    weight = np.broadcast_to(mesh["weight"], np.shape(values))
    return float(np.sum(weight * values) / np.sum(weight))


def rms(values, mesh):
    return np.sqrt(mean(np.asarray(values)**2, mesh))


def pattern_minimum(jet, mesh):
    zero = (jet["u"] * jet["omega_R"] + jet["v"] / jet["R"] * jet["omega_theta"]
            + jet["omega"] * jet["div"]) / jet["curl_scale"]
    slope = -jet["omega_theta"] / jet["curl_scale"]
    denominator = mean(slope**2, mesh)
    value = -mean(zero * slope, mesh) / denominator if denominator > 1e-25 else 0.
    return {"omega_p_kms_kpc": value, "omega_enters_curl": denominator > 1e-25,
            "normalized_curl_rms_at_zero": rms(zero, mesh),
            "normalized_curl_rms_at_minimum": rms(zero + value * slope, mesh)}


def describe(field, jet, mesh):
    continuity = rms(field["continuity_per_density"], mesh)
    curl = rms(field["curl"], mesh)
    difference = np.hypot(field["g_R"] + jet["gravity_scale"], field["g_phi"])
    return {"curl_rms_kms2_kpc2": curl, "normalized_curl_rms": rms(field["curl"] / jet["curl_scale"], mesh),
            "vorticity_residual_timescale_gyr": KPC_PER_KMS_GYR * rms(jet["omega"], mesh) / curl if curl > 0 else None,
            "continuity_rms_kms_kpc": continuity, "continuity_rms_gyr_inverse": continuity / KPC_PER_KMS_GYR,
            "continuity_timescale_gyr": KPC_PER_KMS_GYR / continuity if continuity > 0 else None,
            "orbital_period_area_mean_gyr": mean(2 * np.pi * jet["R"] / jet["V"], mesh) * KPC_PER_KMS_GYR,
            "required_force_minus_fixed_axisymmetric_rms_fraction": rms(difference / jet["gravity_scale"], mesh),
            "pressure_acceleration_rms_fraction": rms(field["pressure_acceleration"] / jet["gravity_scale"], mesh),
            "max_abs_mean_Rgphi_kms2": float(np.max(np.abs(np.mean(jet["R"] * field["g_phi"], axis=1))))}
