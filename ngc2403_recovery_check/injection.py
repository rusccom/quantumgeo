"""Two distinct potentials with exactly the same projected emission cube."""
import numpy as np
from scipy.optimize import brentq

from ngc2403_recovery_check.config import SETTINGS
from ngc2403_recovery_check.equations import balance_report
from ngc2403_recovery_check.forward import render
from ngc2403_recovery_check.model import monopole_speed, observable_parameters, physical_model


def truth_parameters(context, operator):
    radius, speed = SETTINGS["reference_radius_kpc"], SETTINGS["reference_monopole_speed_kms"]
    sx, sound = SETTINGS["source_sx_kpc"], SETTINGS["sound_speed_kms"]
    angle = np.deg2rad(context["theory"]["inclination_deg"])
    gradient = np.sqrt((speed / radius)**2 - (sound / sx)**2) * np.sin(angle)
    parameters = np.array([0., np.log(sx), np.log(sx * np.cos(angle)), gradient, np.log(sound), context["theory"]["systemic_kms"]])
    signal = render(parameters, operator)
    parameters[0] = np.log(np.median(context["amplitude"]) / np.median(signal.max(axis=1)))
    return parameters


def equivalent_inclination(parameters, target_speed):
    return brentq(lambda angle: monopole_speed(parameters, angle) - target_speed, 40., 80., xtol=1e-12)


def potential_family(parameters, inclination):
    speed = monopole_speed(parameters, inclination)
    targets = {"reference": speed, "lower_potential": speed - SETTINGS["potential_difference_kms"],
               "higher_potential": speed + SETTINGS["potential_difference_kms"]}
    return {name: physical_model(parameters, equivalent_inclination(parameters, target))
            for name, target in targets.items()}


def equality_report(parameters, operator, family):
    reference = render(parameters, operator)
    records = {}
    for name, model in family.items():
        reproduced = render(observable_parameters(model), operator)
        records[name] = {"physical_model": model, "equation_checks": balance_report(model),
                         "monopole_speed_at_3kpc_kms": monopole_speed(parameters, model["inclination_deg"]),
                         "max_spectral_difference_noise_units": float(np.max(np.abs(reproduced - reference))),
                         "rms_spectral_difference_noise_units": float(np.sqrt(np.mean((reproduced - reference)**2))),
                         "intrinsic_density_axis_ratio": model["sy_kpc"] / model["sx_kpc"]}
    return records
