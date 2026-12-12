"""Positive inward anomalous acceleration, evaluated without cancellation."""
import numpy as np


def dt_anomaly(g_newton, scale):
    return 2 * scale / (np.sqrt(1 + 2 * scale / g_newton) + 1)


def full_t_anomaly(g_newton, scale):
    ratio = scale / g_newton
    inner = np.hypot(1.0, 2 * ratio)
    outer = np.sqrt((1 + inner) / 2)
    return (2 * scale * ratio) / ((inner + 1) * (outer + 1))


ANOMALIES = {"dt": dt_anomaly, "full_t": full_t_anomaly}
