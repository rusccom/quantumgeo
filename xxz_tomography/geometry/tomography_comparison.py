import numpy as np

from xxz_tomography.tomography import interval_velocity
from xxz_tomography.xxz import reduced_rho

from .spin_sector import solve_sector


def local_density(size, delta, block):
    sector = solve_sector(size, delta)
    full = np.zeros(1 << size)
    full[sector.states] = sector.ground
    return reduced_rho(full, size, block)


def comparison(model):
    size, delta, block = model["size"], model["delta"], 6
    rho = local_density(size, delta, block)
    velocity, _, fit_error, _ = interval_velocity(rho, size, block, delta)
    other = [interval_velocity(rho, size, block, delta, floor)[0] for floor in (1e-12, 1e-14)]
    wave, bethe = model["wave_velocity"], model["bethe_velocity"]
    return dict(size=size, delta=delta, block=block, modular_velocity=float(velocity),
                wave_velocity=wave, bethe_velocity=bethe, modular_fit_error=float(fit_error),
                relative_difference_modular_to_wave=float(velocity / wave - 1),
                relative_difference_wave_to_bethe=float(wave / bethe - 1),
                density_min_eigenvalue=float(np.linalg.eigvalsh(rho)[0]),
                velocity_floor_sensitivity=float(max(abs(x - velocity) for x in other)))
