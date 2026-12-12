"""Independent rendering through the shared finite beam/channel operator."""
import numpy as np

from ngc2403_forward_check.spectra import extract_models, mixture_chunk
from ngc2403_recovery_check.forward import render
from ngc2403_recovery_check.sky import quadrature_positions


def numerical_profiles(context, operator, parameters, sampling):
    positions, kernel = quadrature_positions(context, sampling)
    flux, sx, sy = np.exp(parameters[:3])
    brightness = flux * np.exp(-.5 * ((positions[:, :, 0] / sx)**2 + (positions[:, :, 1] / sy)**2))
    centers = parameters[5] + parameters[3] * positions[:, :, 0]
    weight = brightness * kernel
    blocks = [mixture_chunk(centers[start:start+12], weight[start:start+12], operator["axis"], np.exp(parameters[4]))
              for start in range(0, len(centers), 12)]
    return np.concatenate(blocks) / operator["noise_jy_beam"][:, None]


def spatial_convergence(context, operator, parameters):
    exact = render(parameters, operator)
    reference = extract_models(context, exact)
    output = []
    for sampling in (1, 2):
        profiles = numerical_profiles(context, operator, parameters, sampling)
        extracted = extract_models(context, profiles)
        difference = float(np.max(np.abs(extracted["gaussian"] - reference["gaussian"])))
        output.append({"sampling_per_pixel": sampling, "max_profile_difference_noise_units": float(np.max(np.abs(profiles - exact))),
                       "max_gaussian_velocity_difference_kms": difference, "within_0_02_kms": difference < .02})
        print({"analytic_vs_spatial_quadrature": sampling, "max_velocity_difference_kms": difference}, flush=True)
    return output
