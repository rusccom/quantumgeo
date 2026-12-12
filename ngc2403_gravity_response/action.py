"""One full GQUMOND action, with QUMOND obtained exactly at ell=0."""
import numpy as np

from gqumond_screening_check.response import response
from ngc2403_gravity_response.harmonics import azimuth_project
from ngc2403_gravity_response.weak import flux_moments

VECTOR = ("r", "theta", "phi")
TENSOR = ("rr", "rtheta", "rphi", "thetatheta", "thetaphi", "phiphi")


def real_jet(background, perturbation, phi):
    phase = np.exp(2j*phi)
    return {key: np.real(background[key][..., None]+perturbation[key][..., None]*phase) for key in background}


def action_flux(jet, parameters):
    u = sum(jet[key]**2 for key in VECTOR)
    w = sum(jet[key]**2 for key in ("rr", "thetatheta", "phiphi"))
    w += 2*sum(jet[key]**2 for key in ("rtheta", "rphi", "thetaphi"))
    total = u+parameters["ell_kpc"]**2*w
    if np.any(total <= 0):
        raise ValueError("Force-and-Hessian zero requires an analytic local action limit")
    excess, _, difference = response(np.sqrt(total)/parameters["a0_kms2_kpc"])
    fraction = u/total
    alpha, beta = 1+excess-(1-fraction)*difference, fraction*difference
    return {key: alpha*jet[key] for key in VECTOR}, {key: parameters["ell_kpc"]**2*beta*jet[key] for key in TENSOR}


def projected_moments(background, perturbation, bases, options):
    phi = np.arange(options["azimuth_count"])*2*np.pi/options["azimuth_count"]
    vector, tensor = action_flux(real_jet(background, perturbation, phi), options)
    output = {}
    for m, angular in bases.items():
        projected_vector = {key: azimuth_project(value, phi, m) for key, value in vector.items()}
        projected_tensor = {key: azimuth_project(value, phi, m) for key, value in tensor.items()}
        output[m] = flux_moments(projected_vector, projected_tensor, angular)
    return output
