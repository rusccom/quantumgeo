"""Continuous source/receiver bilinear checks, independent of nodal kernel weights."""
import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre

from gqumond_disk_check.density_profile import radial_profile, surface_density
from ngc2403_gravity_response.harmonics import project
from ngc2403_gravity_response.newtonian import component_density
from ngc2403_gravity_response.receiver import prepare_receiver, project_receiver


def actual_surface(source, direction, radius):
    knots, sigma = source["radius_kpc"], source["gas_surface0_msun_pc2"]
    profile = radial_profile(knots, sigma*1e6)
    ratio = CubicSpline(knots, direction/sigma, bc_type=((1, 0j), (1, 0j)))
    fraction = np.where(radius <= knots[-1], ratio(np.clip(radius, 0., knots[-1])), 0.)
    return surface_density(radius, profile)*fraction


def planar_grid(step):
    edges = np.linspace(0., 30., int(round(30./step))+1)
    nodes, weights = roots_legendre(4)
    middle, width = (edges[:-1]+edges[1:])/2, np.diff(edges)/2
    return (middle[:, None]+width[:, None]*nodes).ravel(), (width[:, None]*weights).ravel()


def projected_fields(prepared, fields, radius, order):
    output = {name: {key: [] for key in ("potential", "first")} for name in fields}
    for start in range(0, len(radius), 32):
        receiver = prepare_receiver(prepared["radius_kpc"], prepared["bases"][2],
                                    radius[start:start+32], prepared["source"]["gas_height_kpc"], order)
        for name, harmonic in fields.items():
            calculated = project_receiver(harmonic, receiver)
            for key in output[name]:
                output[name][key].append(calculated[key])
    return {name: {key: np.concatenate(parts) for key, parts in values.items()}
            for name, values in output.items()}


def matrix_record(matrix):
    scale = max(float(np.linalg.norm(matrix)), 1e-30)
    cross_scale = max(float(np.sqrt(abs(matrix[0, 0]*matrix[1, 1]))), 1e-30)
    entries = [[{"real": float(value.real), "imaginary": float(value.imag)} for value in row] for row in matrix]
    return {"entries": entries, "relative_Hermitian_defect": float(np.linalg.norm(matrix-matrix.conj().T)/scale),
            "cross_defect_over_self_pair_scale": float(abs(matrix[0, 1]-matrix[1, 0].conjugate())/cross_scale),
            "scope": "Two smooth source directions; no positivity, all-direction operator, or dynamical stability conclusion."}


def planar_pairing(prepared, fields, directions, step):
    if len(directions) != 2 or tuple(fields) != tuple(directions):
        raise ValueError("Pairing requires the same two ordered source/field directions")
    radius, weight = planar_grid(step)
    projected = projected_fields(prepared, fields, radius, 128)
    source = [actual_surface(prepared["source"], value, radius) for value in directions.values()]
    potentials = [value["potential"] for value in projected.values()]
    matrix = np.asarray([[np.sum(weight*radius*a.conj()*b) for b in potentials] for a in source])
    return matrix, {"radius_kpc": radius, "weight_kpc": weight, "surface_directions": np.asarray(source),
                    "averaged_potentials": np.asarray(potentials)}


def volume_density_coefficients(prepared, directions):
    radius, basis, source = prepared["radius_kpc"], prepared["bases"][2], prepared["source"]
    return [project(component_density(source | {"gas_surface2_msun_pc2": value}, (radius, basis), "gas", 2), basis)
            for value in directions.values()]


def volume_pairing(prepared, fields, directions):
    if len(directions) != 2 or tuple(fields) != tuple(directions):
        raise ValueError("Pairing requires the same two ordered source/field directions")
    radius, basis = prepared["radius_kpc"], prepared["bases"][2]
    densities = volume_density_coefficients(prepared, directions)
    potentials = [field["potential_coefficients"] for field in fields.values()]
    matrix, trapezoid = np.zeros((2, 2), complex), np.zeros((2, 2), complex)
    for row, density in enumerate(densities):
        for column, potential in enumerate(potentials):
            integrand = radius**2*np.sum(density.conj()*potential/basis["normalization"], axis=1)
            matrix[row, column] = simpson(integrand, x=radius)
            trapezoid[row, column] = np.trapezoid(integrand, x=radius)
    error = float(np.linalg.norm(matrix-trapezoid)/np.linalg.norm(matrix))
    return matrix, {"radial_samples": len(radius), "Simpson_to_trapezoid_relative_difference": error,
                    "scope": "Spherical volume pairing uses the actual runtime density lift and associated-Legendre orthogonality; the common azimuthal pi factor is omitted in both volume and planar integrals."}
