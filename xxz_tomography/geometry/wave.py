import numpy as np

from .arrival import unfold


def fundamental_mode(data):
    time = data["time"]
    response = np.fft.rfft(unfold(data["point_chi"]), axis=1)[:, 1].real
    crossing = np.flatnonzero(response[2:] * np.sign(response[1]) <= 0)
    if not len(crossing) or abs(response[1]) < 1e-14:
        raise ArithmeticError("Lowest nonzero momentum mode lacks a resolved half period")
    i = crossing[0] + 2
    zero = time[i - 1] - response[i - 1] * (time[i] - time[i - 1]) / (response[i] - response[i - 1])
    harmonic = np.sin(np.pi * time / zero)
    amplitude = (harmonic @ response) / (harmonic @ harmonic)
    error = np.linalg.norm(response - amplitude * harmonic) / np.linalg.norm(response)
    return dict(wave_velocity=float(data["size"] / (2 * zero)), wave_half_period=float(zero),
                wave_relative_sine_residual=float(error))
