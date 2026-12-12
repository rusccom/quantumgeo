"""Associated-Legendre basis with Re[amplitude exp(i m phi)] normalization."""
import numpy as np
from scipy.special import gammaln, lpmv, roots_legendre


def angular_basis(m, maximum, count):
    mu, weights = roots_legendre(2*count)
    mu, weights = mu[count:], weights[count:]
    degree = np.arange(m, maximum+1, 2)
    p = lpmv(m, degree[:, None], mu)
    previous = lpmv(m, np.maximum(degree-1, m)[:, None], mu)
    previous[degree == m] = 0.
    derivative = ((degree+m)[:, None]*previous-degree[:, None]*mu*p)/(1-mu**2)
    sine = np.sqrt(1-mu**2)
    pt = -sine*derivative
    ptt = -mu/sine*pt-(degree*(degree+1))[:, None]*p+m*m*p/sine**2
    normalization = (2*degree+1)/2*np.exp(gammaln(degree-m+1)-gammaln(degree+m+1))
    return {"m": m, "degree": degree, "mu": mu, "weight": weights, "sin": sine, "cot": mu/sine,
            "P": p, "Pt": pt, "Ptt": ptt, "normalization": normalization, "midplane": lpmv(m, degree, 0.)}


def moment(values, polynomial, angular):
    return 2*values @ (polynomial*angular["weight"]).T


def project(values, angular):
    return moment(values, angular["P"], angular)*angular["normalization"]


def azimuth_project(values, phi, m):
    return (1 if m == 0 else 2)*np.mean(values*np.exp(-1j*m*phi), axis=-1)
