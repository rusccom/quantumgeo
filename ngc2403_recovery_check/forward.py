"""Closed Gaussian spatial convolution and exact channel integration."""
import numpy as np
from scipy.special import ndtr

from ngc2403_forward_check.spectra import channel_edges


def convolved_moments(parameters, operator):
    flux, sx, sky_y = np.exp(parameters[:3])
    gradient, sound, systemic = parameters[3], np.exp(parameters[4]), parameters[5]
    source = np.diag([sx**2, sky_y**2])
    total = source + operator["beam_covariance"]
    inverse = np.linalg.inv(total)
    posterior = source - source @ inverse @ source
    mean_position = operator["position"] @ inverse @ source
    exponent = np.sum(operator["position"] * (operator["position"] @ inverse), axis=1)
    intensity = flux * np.sqrt(np.linalg.det(source) / np.linalg.det(total)) * np.exp(-.5 * exponent)
    return intensity, systemic + gradient * mean_position[:, 0], np.sqrt(sound**2 + gradient**2 * posterior[0, 0])


def render(parameters, operator):
    intensity, center, width = convolved_moments(parameters, operator)
    lower, upper = channel_edges(operator["axis"])
    probability = ndtr((upper[None, :] - center[:, None]) / width) - ndtr((lower[None, :] - center[:, None]) / width)
    return intensity[:, None] * probability / (upper - lower)[None, :] / operator["noise_jy_beam"][:, None]


def initialize_from_data(data, operator):
    lower, upper = channel_edges(operator["axis"])
    flux = np.sum(data * operator["noise_jy_beam"][:, None] * (upper - lower), axis=1)
    amplitude = max(float(np.median(flux)) * 2, 1e-8)
    return np.array([np.log(amplitude), np.log(2.5), np.log(1.3), 30., np.log(12.), 133.])
