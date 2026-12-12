"""Continuum solid-body epicyclic-pressure wave, independent of discretization."""
import numpy as np

from ngc2403_evolution_check.config import KMS_KPC_TO_MYR
from ngc2403_evolution_check.dynamics import unpack_state

OMEGA, SOUND, EPSILON, DURATION = 30., 10., .001, 200.


def control_kernel(count):
    radius = np.linspace(1., 5., count)
    return {"radius": radius, "kernel": np.zeros((count, count-2)), "star_phi": np.zeros(count, complex),
            "force0": OMEGA**2*radius+SOUND**2/radius, "force0_prime": OMEGA**2-SOUND**2/radius**2,
            "log_surface": -np.log(radius), "log_surface_prime": -1/radius, "log_surface_second": 1/radius**2}


def exact_state(work, time):
    radius = work["radius"]
    wave = 2*np.pi/(radius[-1]-radius[0])
    frequency = np.sqrt(4*OMEGA**2+SOUND**2*wave**2)
    phase, spatial = frequency*time*KMS_KPC_TO_MYR, wave*(radius-radius[0])
    radial = -SOUND**2*wave*EPSILON*np.sin(phase)*np.cos(spatial)/frequency
    tangent = 2*OMEGA*SOUND**2*wave*EPSILON*(1-np.cos(phase))*np.cos(spatial)/frequency**2
    density = EPSILON*(1-SOUND**2*wave**2*(1-np.cos(phase))/frequency**2)*np.sin(spatial)
    return np.r_[radial, tangent, density[1:-1]].astype(complex)


def component_error(state, expected, work):
    values = unpack_state(state-expected, len(work["radius"]))
    return np.array([np.max(abs(values[key]))/scale for key, scale in
                     (("U", EPSILON*SOUND), ("V", EPSILON*SOUND), ("S", EPSILON))])
