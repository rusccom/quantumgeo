"""Residuals of the three original linear equations, not only the BVP form."""
import numpy as np

from ngc2403_response_check.background import background_values
from ngc2403_response_check.solver import amplitudes


def linear_residuals(solved):
    settings, background = solved["settings"], solved["background"]
    radius = np.linspace(settings["inner_kpc"], settings["outer_kpc"], 3001)
    state = amplitudes(radius, solved)
    derivative = solved["solution"](radius, 1)
    values = background_values(radius, background)
    omega, sound, mode = values["omega"], settings["sound_kms"], settings["mode"]
    shifted = mode * (omega - settings["pattern_kms_kpc"])
    radial = 1j*shifted*state["U"] - 2*omega*state["V"] + sound**2*derivative[0]
    azimuthal = 1j*shifted*state["V"] + values["kappa2"]*state["U"]/(2*omega) + 1j*mode*state["W"]/radius
    continuity = 1j*shifted*state["S"] + sound*derivative[1]
    continuity += (values["log_gradient"]+1/radius)*state["U"] + 1j*mode*state["V"]/radius
    return {"max_radial_euler_residual_kms2_kpc": float(np.max(np.abs(radial))),
            "max_azimuthal_euler_residual_kms2_kpc": float(np.max(np.abs(azimuthal))),
            "max_continuity_residual_kms_kpc": float(np.max(np.abs(continuity)))}
