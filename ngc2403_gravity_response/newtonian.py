"""Finite-thickness source harmonics and exact isolated radial Poisson kernels."""
import numpy as np
from scipy.interpolate import CubicSpline

from gqumond_disk_check.density_profile import radial_profile, surface_density
from gqumond_disk_check.disk_model import GRAVITY
from gqumond_disk_check.multipoles import radial_integrals
from ngc2403_gravity_response.harmonics import project


def component_density(source, grid, component, harmonic):
    r, angular = grid
    radius = source["radius_kpc"]
    sigma0 = source[component+"_surface0_msun_pc2"]
    profile = radial_profile(radius, sigma0*1e6)
    cylindrical = r[:, None]*angular["sin"]
    height = source[component+"_height_kpc"]
    exponential = np.exp(-2*np.abs(r[:, None]*angular["mu"]/height))
    density = surface_density(cylindrical, profile)*2*exponential/(height*(1+exponential)**2)
    if harmonic == 0:
        return density
    ratio = source.get(component+"_surface2_msun_pc2", np.zeros(len(radius), complex))/sigma0
    smooth = CubicSpline(radius, ratio, bc_type=((1, 0j), (1, 0j)))
    fraction = np.where(cylindrical <= radius[-1], smooth(np.clip(cylindrical, 0., radius[-1])), 0.)
    if np.max(np.abs(fraction)) > 1.000001:
        raise ValueError("Interpolated component |Sigma2| exceeds Sigma0; positive source required")
    return density*fraction


def poisson_coefficients(radius, density, angular):
    degree = angular["degree"]
    source = 4*np.pi*GRAVITY*project(density, angular)
    inner, outer = radial_integrals(radius, source*radius[:, None]**2, source*radius[:, None]**2, degree)
    potential = -(inner+outer)/(2*degree+1)
    first = ((degree+1)*inner-degree*outer)/(2*degree+1)/radius[:, None]
    second = source-2*first/radius[:, None]+degree*(degree+1)*potential/radius[:, None]**2
    return {"potential": potential, "first": first, "second": second}


def source_coefficients(source, grid, harmonic):
    density = sum(component_density(source, grid, name, harmonic) for name in ("star", "gas"))
    return poisson_coefficients(grid[0], density, grid[1])


def harmonic_jet(radius, coefficients, angular):
    r, m = radius[:, None], angular["m"]
    value, first, second = [coefficients[key] for key in ("potential", "first", "second")]
    p, pt, ptt = angular["P"], angular["Pt"], angular["Ptt"]
    phi, theta = value@p, value@pt
    pr, pp = first@p, 1j*m*phi/(r*angular["sin"])
    return {"r": pr, "theta": theta/r, "phi": pp, "rr": second@p,
            "rtheta": (first@pt-theta/r)/r, "rphi": 1j*m*(pr-phi/r)/(r*angular["sin"]),
            "thetatheta": pr/r+value@ptt/r**2,
            "phiphi": pr/r+(angular["cot"]*theta-m*m*phi/angular["sin"]**2)/r**2,
            "thetaphi": 1j*m*(theta-angular["cot"]*phi)/(r*r*angular["sin"])}
