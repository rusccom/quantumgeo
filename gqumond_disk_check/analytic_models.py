"""Smooth potential-density pairs for independent disk-solver benchmarks."""
import numpy as np


def miyamoto_nagai(cyl_radius, height, model):
    """Positive potential gradient and orthonormal cylindrical Hessian."""
    radius, z = np.broadcast_arrays(cyl_radius, height)
    a, b = model["radial_scale"], model["vertical_scale"]
    mass, gravity = model["mass"], model.get("G", 1.0)
    q = np.sqrt(z * z + b * b)
    u = a + q
    d = radius * radius + u * u
    prefactor = gravity * mass / d ** 1.5
    vertical = u * z / q
    density = mass * b * b * (a * radius * radius + (a + 3 * q) * u * u)
    density /= 4 * np.pi * q ** 3 * d ** 2.5
    return {"density": density, "potential": -gravity * mass / np.sqrt(d),
            "p_R": prefactor * radius, "p_z": prefactor * vertical,
            "H_RR": prefactor * (1 - 3 * radius * radius / d),
            "H_Rz": -3 * prefactor * radius * vertical / d,
            "H_zz": prefactor * (1 + a * b * b / q ** 3 - 3 * vertical ** 2 / d),
            "H_phiphi": prefactor}


def spherical_jet(radius, cosine, model):
    """Miyamoto-Nagai field in the orthonormal (r,theta,phi) basis."""
    sine = np.sqrt(1 - np.asarray(cosine) ** 2)
    field = miyamoto_nagai(radius * sine, radius * cosine, model)
    rr, rz, zz = field["H_RR"], field["H_Rz"], field["H_zz"]
    return {"density": field["density"], "potential": field["potential"],
            "p_r": sine * field["p_R"] + cosine * field["p_z"],
            "p_theta": cosine * field["p_R"] - sine * field["p_z"],
            "H_rr": sine ** 2 * rr + 2 * sine * cosine * rz + cosine ** 2 * zz,
            "H_rtheta": sine * cosine * (rr - zz) + (cosine ** 2 - sine ** 2) * rz,
            "H_thetatheta": cosine ** 2 * rr - 2 * sine * cosine * rz + sine ** 2 * zz,
            "H_phiphi": field["H_phiphi"]}


def plummer(cyl_radius, height, model):
    """Plummer field with model mass, scale and optional G, all consistent units."""
    disk = {"mass": model["mass"], "G": model.get("G", 1.0),
            "radial_scale": 0.0, "vertical_scale": model["scale"]}
    return miyamoto_nagai(cyl_radius, height, disk)
