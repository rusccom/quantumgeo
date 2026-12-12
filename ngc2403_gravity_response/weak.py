"""Generalized weak Green solution, including its local Hessian contact term."""
import numpy as np
from scipy.interpolate import CubicSpline

from gqumond_disk_check.multipoles import radial_integrals
from ngc2403_gravity_response.harmonics import moment


def flux_moments(vector, tensor, angular):
    p, pt, m = angular["P"], angular["Pt"], angular["m"]
    phi = -1j*m*p/angular["sin"]
    cross = -2j*m*(pt-angular["cot"]*p)/angular["sin"]
    pp = angular["cot"]*pt-m*m*p/angular["sin"]**2
    integral = lambda value, polynomial: moment(value, polynomial, angular)
    return {"A0": integral(vector["r"], p),
            "A1": integral(vector["theta"], pt)+integral(vector["phi"], phi),
            "T0": integral(tensor["rr"], p),
            "T1": integral(tensor["rtheta"], pt)+integral(tensor["rphi"], phi),
            "T2": integral(tensor["thetatheta"]+tensor["phiphi"], p),
            "T3": integral(tensor["thetatheta"], angular["Ptt"])+integral(tensor["thetaphi"], cross)+integral(tensor["phiphi"], pp)}


def radial_source(radius, moments, power):
    a0, a1, t0, t1, t2, t3 = [moments[key] for key in ("A0", "A1", "T0", "T1", "T2", "T3")]
    return radius[:, None]*(power*a0+a1)+power*(power-1)*t0+2*(power-1)*t1+power*t2+t3


def weak_solution(radius, moments, angular):
    degree, normalization = angular["degree"], angular["normalization"]
    inside, outside = radial_source(radius, moments, degree), radial_source(radius, moments, -degree-1)
    inner, outer = radial_integrals(radius, inside, outside, degree)
    derivative = CubicSpline(np.log(radius), moments["T0"], axis=0)(np.log(radius), 1)
    potential = normalization*((inner+outer)/(2*degree+1)-moments["T0"])
    first = -(degree+1)*inner+degree*outer+inside-outside-(2*degree+1)*derivative
    first *= normalization/(2*degree+1)/radius[:, None]
    return {"potential": potential@angular["midplane"], "first": first@angular["midplane"],
            "potential_coefficients": potential, "first_coefficients": first}
