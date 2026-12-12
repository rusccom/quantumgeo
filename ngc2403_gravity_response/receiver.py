"""Gas-height average of an even three-dimensional harmonic potential."""
import numpy as np
from scipy.special import lpmv, roots_legendre

HEIGHT_EXTENT = 20.
CHUNK_ROWS = 32


def real_scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(name+" must be a finite real scalar")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(name+" must be a finite real scalar")
    return number


def radial_vector(values, name, increasing=False):
    if np.iscomplexobj(values):
        raise ValueError(name+" must be real")
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or not len(vector) or np.any(~np.isfinite(vector)) or np.any(vector <= 0):
        raise ValueError(name+" must be a nonempty positive finite vector")
    if increasing and (len(vector) < 2 or np.any(np.diff(vector) <= 0)):
        raise ValueError(name+" must contain at least two strictly increasing nodes")
    return vector.copy()


def harmonic_degrees(angular):
    mode, original = real_scalar(angular["m"], "Harmonic order"), np.asarray(angular["degree"])
    if mode != int(mode) or mode < 0:
        raise ValueError("The harmonic order must be a nonnegative integer")
    if np.iscomplexobj(original) or original.ndim != 1 or not len(original) or np.any(~np.isfinite(original)):
        raise ValueError("Harmonic degrees must form a nonempty finite vector")
    degrees = original.astype(int)
    if np.any(degrees != original) or np.any(np.diff(degrees) <= 0) or np.any(degrees < mode):
        raise ValueError("Harmonic degrees must be increasing integers no smaller than m")
    if np.any((degrees-int(mode)) % 2):
        raise ValueError("The positive-height receiver requires reflection-even harmonics")
    return int(mode), degrees


def height_quadrature(height, order):
    height, order = real_scalar(height, "Receiving height"), real_scalar(order, "Quadrature order")
    if height <= 0:
        raise ValueError("The receiving height must be positive and finite")
    if order != int(order) or order < 2:
        raise ValueError("Vertical quadrature order must be an integer of at least two")
    nodes, weights = roots_legendre(int(order))
    scaled = HEIGHT_EXTENT*(nodes+1)/2
    exponential = np.exp(-2*scaled)
    weight = weights*HEIGHT_EXTENT/2*4*exponential/(1+exponential)**2
    return height*scaled, weight


def spherical_geometry(radial, cylindrical, height, order):
    vertical, weights = height_quadrature(height, order)
    spherical = np.hypot(cylindrical[:, None], vertical[None, :])
    if np.any(~np.isfinite(spherical)) or np.any(spherical < radial[0]) or np.any(spherical > radial[-1]):
        raise ValueError("Every vertical receiver node must lie inside the supplied spherical radial grid")
    return {"spherical": spherical, "sin": cylindrical[:, None]/spherical,
            "mu": vertical[None, :]/spherical, "weight": weights, "z": vertical}


def hermite_weights(radial, spherical):
    cells = np.minimum(np.searchsorted(radial, spherical, side="right")-1, len(radial)-2)
    width = radial[cells+1]-radial[cells]
    fraction = (spherical-radial[cells])/width
    square, cube = fraction*fraction, fraction*fraction*fraction
    values = np.stack((2*cube-3*square+1, width*(cube-2*square+fraction),
                       -2*cube+3*square, width*(cube-square)))
    first = np.stack(((6*square-6*fraction)/width, 3*square-4*fraction+1,
                      (-6*square+6*fraction)/width, 3*square-2*fraction))
    return {"cells": cells, "hermite_value": values, "hermite_first": first}


def weighted_basis(geometry, mode, degrees):
    mu, sine, radius = [geometry[key] for key in ("mu", "sin", "spherical")]
    shape = mu.shape+(len(degrees),)
    value, angular = np.empty(shape), np.empty(shape)
    previous, current = np.zeros_like(mu), lpmv(mode, mode, mu)
    column = {int(degree): index for index, degree in enumerate(degrees)}
    for degree in range(mode, int(degrees[-1])+1):
        if degree in column:
            index = column[degree]
            theta = (degree*mu*current-(degree+mode)*previous)/sine
            value[..., index] = current*geometry["weight"]
            angular[..., index] = theta*mu/radius*geometry["weight"]
        following = ((2*degree+1)*mu*current-(degree+mode)*previous)/(degree-mode+1)
        previous, current = current, following
    if not np.all(np.isfinite(value)) or not np.all(np.isfinite(angular)):
        raise FloatingPointError("The receiver angular basis is nonfinite")
    return {"weighted_basis": value, "weighted_angular_first": angular}


def immutable(record):
    for value in record.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return record


def prepare_receiver(radial, angular, cylindrical, height, order=64):
    radial = radial_vector(radial, "Spherical radial grid", True)
    cylindrical = radial_vector(cylindrical, "Cylindrical receiver grid")
    mode, degrees = harmonic_degrees(angular)
    geometry = spherical_geometry(radial, cylindrical, height, order)
    tail = 2*np.exp(-2*HEIGHT_EXTENT)/(1+np.exp(-2*HEIGHT_EXTENT))
    record = {"radial": radial, "cylindrical": cylindrical, "mode": mode, "degree": degrees,
              "height_kpc": float(height), "order": int(order), "height_extent": HEIGHT_EXTENT,
              "omitted_weight": float(tail), "quadrature_weight_sum": float(np.sum(geometry["weight"])),
              "quadrature": "Gauss-Legendre in z/h on [0,20], weighted by sech^2(z/h), without renormalization",
              "scope": "Even-in-z fixed-height average. The omitted weight is not a universal potential/force error bound."}
    record.update(geometry | hermite_weights(radial, geometry["spherical"]))
    record.update(weighted_basis(geometry, mode, degrees))
    return immutable(record)


def coefficient_arrays(solution, receiver):
    values, first = [np.asarray(solution[key]) for key in ("potential_coefficients", "first_coefficients")]
    shape = (len(receiver["radial"]), len(receiver["degree"]))
    if values.shape != shape or first.shape != shape:
        raise ValueError("Potential and radial derivative coefficients must match the receiver radial/harmonic grid")
    if np.any(~np.isfinite(values)) or np.any(~np.isfinite(first)):
        raise ValueError("Receiver coefficients must all be finite")
    return values, first


def interpolate_chunk(coefficients, receiver, selected):
    cells = receiver["cells"][selected]
    shape = cells.shape+(len(receiver["degree"]),)
    dtype = np.result_type(*coefficients, np.float64)
    potential, first = np.zeros(shape, dtype=dtype), np.zeros(shape, dtype=dtype)
    for index, (coefficient, offset) in enumerate(((coefficients[0], 0), (coefficients[1], 0),
                                                (coefficients[0], 1), (coefficients[1], 1))):
        samples = coefficient[cells+offset]
        potential += receiver["hermite_value"][index, selected, :, None]*samples
        first += receiver["hermite_first"][index, selected, :, None]*samples
    return potential, first


def project_chunk(coefficients, receiver, selected):
    potential, first = interpolate_chunk(coefficients, receiver, selected)
    basis = receiver["weighted_basis"][selected]
    averaged = np.einsum("ijk,ijk->i", potential, basis)
    radial = np.einsum("ijk,ijk,ij->i", first, basis, receiver["sin"][selected])
    radial += np.einsum("ijk,ijk->i", potential, receiver["weighted_angular_first"][selected])
    return averaged, radial


def project_receiver(solution, receiver):
    coefficients = coefficient_arrays(solution, receiver)
    dtype = np.result_type(*coefficients, np.float64)
    potential = np.empty(len(receiver["cylindrical"]), dtype=dtype)
    first = np.empty_like(potential)
    for start in range(0, len(potential), CHUNK_ROWS):
        selected = slice(start, start+CHUNK_ROWS)
        potential[selected], first[selected] = project_chunk(coefficients, receiver, selected)
    if np.any(~np.isfinite(potential)) or np.any(~np.isfinite(first)):
        raise FloatingPointError("The projected potential or cylindrical derivative is nonfinite")
    return {"potential": potential, "first": first}
