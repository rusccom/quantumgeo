"""Force, potential and derivative convergence on explicit physical domains."""
import numpy as np
from scipy.interpolate import CubicSpline


def sampled(result, radius, key):
    return CubicSpline(np.log(result["radius_kpc"]), result[key])(np.log(radius))


def sample_profiles(result, radius):
    values = {key: sampled(result, radius, key) for key in ("g0_kms2_kpc", "phi0_kms2", "phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc")}
    spline = CubicSpline(np.log(result["radius_kpc"]), result["g0_kms2_kpc"])
    values["dg0_dR_kms2_kpc2"] = spline(np.log(radius), 1)/radius
    values["kappa2_kms2_kpc2"] = values["dg0_dR_kms2_kpc2"]+3*values["g0_kms2_kpc"]/radius
    return {"radius_kpc": radius, **values}


def compare_results(first, second, domain=(.5, 12.)):
    radius = np.geomspace(*domain, 401)
    g0, g1 = [sampled(value, radius, "g0_kms2_kpc") for value in (first, second)]
    phi0, phi1 = [sampled(value, radius, "phi2_kms2") for value in (first, second)]
    d0, d1 = [sampled(value, radius, "dphi2_kms2_kpc") for value in (first, second)]
    speed = np.sqrt(np.maximum(radius*g1, 0))
    difference = np.sqrt(np.maximum(radius*g0, 0))-speed
    return {"domain_kpc": list(domain), "max_circular_speed_change_kms": float(np.max(np.abs(difference))),
            "max_phi2_change_kms2": float(np.max(np.abs(phi0-phi1))),
            "phi2_change_relative_to_peak": float(np.max(np.abs(phi0-phi1))/max(np.max(np.abs(phi1)), 1e-20)),
            "max_force2_change_kms2_kpc": float(np.max(np.abs(d0-d1))),
            "force2_change_relative_to_peak": float(np.max(np.abs(d0-d1))/max(np.max(np.abs(d1)), 1e-20))}


def physical_summary(result, domain=(.5, 12.)):
    radius = np.geomspace(*domain, 401)
    profiles = sample_profiles(result, radius)
    force = sampled(result, radius, "g0_kms2_kpc")
    phi2, phi4 = [sampled(result, radius, key) for key in ("phi2_kms2", "phi4_kms2")]
    g2, g4 = [sampled(result, radius, key) for key in ("dphi2_kms2_kpc", "dphi4_kms2_kpc")]
    supported = np.abs(phi2) > max(float(np.max(np.abs(phi2)))*1e-6, 1e-14)
    ratio = float(np.max(2*np.abs(phi4[supported])/np.abs(phi2[supported]))) if np.any(supported) else None
    return {"domain_kpc": list(domain), "minimum_radial_force_kms2_kpc": float(np.min(force)),
            "minimum_kappa2_kms2_kpc2": float(np.min(profiles["kappa2_kms2_kpc2"])),
            "max_tangential_m4_over_m2_where_supported": ratio,
            "max_tangential_m2_over_axisymmetric_force": float(np.max(2*np.abs(phi2)/(radius*force))),
            "max_radial_m2_over_axisymmetric_force": float(np.max(np.abs(g2)/force)),
            "max_tangential_m4_over_axisymmetric_force": float(np.max(4*np.abs(phi4)/(radius*force))),
            "max_radial_m4_over_axisymmetric_force": float(np.max(np.abs(g4)/force))}
