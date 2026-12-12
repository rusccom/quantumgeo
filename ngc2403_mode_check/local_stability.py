"""Frozen-coefficient WKB diagnostic of the existing finite-height gas closure."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import lpmv, roots_legendre

from gqumond_disk_check.disk_model import GRAVITY
from ngc2403_gravity_response.harmonics import angular_basis
from ngc2403_gravity_response.linear import action_coefficients, variation_flux
from ngc2403_gravity_response.newtonian import source_coefficients
from ngc2403_gravity_response.solver import DEFAULT
from ngc2403_response_check.background import background_values, make_background


def newtonian_background(source, settings):
    options = DEFAULT | settings
    radius = np.geomspace(options["r_min_kpc"], options["r_max_kpc"], options["radial_count"])
    angular = angular_basis(0, options["max_degree"], options["angular_count"])
    coefficients = source_coefficients(source, (radius, angular), 0)
    return {"radius": radius, "degree": angular["degree"], "coefficients": coefficients, "options": options}


def spherical_samples(model, cylindrical, height):
    radius = np.hypot(cylindrical, height)
    mu, sine = height/radius, cylindrical/radius
    degree = model["degree"][:, None]
    p = lpmv(0, degree, mu)
    previous = lpmv(0, np.maximum(degree-1, 0), mu)
    pt = (degree*mu*p-degree*previous)/sine
    ptt = -mu/sine*pt-degree*(degree+1)*p
    fields = {key: CubicSpline(model["radius"], value)(radius).T for key, value in model["coefficients"].items()}
    value, first, second = [fields[key] for key in ("potential", "first", "second")]
    gr, gt = np.sum(first*p, axis=0), np.sum(value*pt, axis=0)/radius
    return {"sine": sine, "cosine": mu, "r": gr, "theta": gt, "rr": np.sum(second*p, axis=0),
            "rtheta": (np.sum(first*pt, axis=0)-gt)/radius,
            "thetatheta": gr/radius+np.sum(value*ptt, axis=0)/radius**2,
            "phiphi": gr/radius+mu/sine*gt/radius}


def cartesian_jet(model, radius, height):
    fields = spherical_samples(model, radius, height)
    s, c = fields["sine"], fields["cosine"]
    rr, rt, tt = [fields[key] for key in ("rr", "rtheta", "thetatheta")]
    zero = np.zeros_like(radius)
    return {"r": s*fields["r"]+c*fields["theta"], "theta": c*fields["r"]-s*fields["theta"], "phi": zero,
            "rr": s*s*rr+2*s*c*rt+c*c*tt, "rtheta": s*c*(rr-tt)+(c*c-s*s)*rt,
            "thetatheta": c*c*rr-2*s*c*rt+s*s*tt, "phiphi": fields["phiphi"], "rphi": zero, "thetaphi": zero}


def even_symbol(jet, coefficients, wave, vertical, length):
    """Average the constant-coefficient symbol at +k_z and -k_z."""
    k2 = wave**2+vertical**2
    gk2 = jet["r"]**2*wave**2+jet["theta"]**2*vertical**2
    hkk2 = (jet["rr"]*wave**2+jet["thetatheta"]*vertical**2)**2
    hkk2 += 4*jet["rtheta"]**2*wave**2*vertical**2
    f, difference = coefficients["fraction"], coefficients["difference"]
    g_factor = coefficients["alpha_log"]+2*(1-f)*difference
    h_factor = coefficients["beta_log"]-2*f*difference
    return (coefficients["alpha"]+length**2*coefficients["beta"]*k2
            +(g_factor*gk2+length**4*h_factor*hkk2)/(coefficients["total"]*k2))


def vertical_quadrature(wave, height, count):
    nodes, weight = roots_legendre(count)
    angle = (nodes+1)*np.pi/4
    vertical = wave[:, None]*np.tan(angle)
    x = np.pi*height*vertical/2
    transform = np.ones_like(x) if height == 0 else 2*x*np.exp(-x)/(-np.expm1(-2*x))
    return vertical, transform*weight/2


def gravity_kernel(jet, wavelength, parameters, height, count):
    wave = 2*np.pi/wavelength
    vertical, weights = vertical_quadrature(wave, height, count)
    coefficients = action_coefficients(jet, parameters)
    kernel = []
    for index in range(len(jet["r"])):
        local = {key: value[index] for key, value in jet.items()}
        chosen = {key: value[index] for key, value in coefficients.items()}
        symbol = even_symbol(local, chosen, wave[:, None], vertical, parameters["ell_kpc"])
        kernel.append(np.sum(weights*symbol, axis=1))
    return np.asarray(kernel)


def equilibrium(source, field, radius, sound):
    background = make_background(source, field, {"sound_kms": sound})
    values = background_values(radius, background)
    values["kappa"] = np.sqrt(values["kappa2"])
    values["Q_N_reference"] = sound*values["kappa"]/(np.pi*GRAVITY*values["surface"]*1e6)
    values["pressure_force_fraction"] = sound**2*values["log_gradient"]/values["force"]
    return values


def dispersion(values, wavelength, kernel, sound):
    wave = 2*np.pi/wavelength
    restoring = values["kappa2"][:, None]+sound**2*wave**2
    gravity = 2*np.pi*GRAVITY*values["surface"][:, None]*1e6*wave*kernel
    return restoring-gravity


def radial_ordering(radius, values, jet, wavelength):
    gradients = [1/radius, abs(values["log_gradient"])]
    for profile in (values["kappa"], jet["r"]):
        gradients.append(abs(CubicSpline(radius, np.log(abs(profile)))(radius, 1)))
    return np.max(gradients, axis=0)[:, None]*wavelength/(2*np.pi)


def flux_symbol_control(jet, parameters):
    coefficients = action_coefficients(jet, parameters)
    wave, vertical = 2.3, 1.7
    result = []
    for sign in (1., -1.):
        q = sign*vertical
        changed = {"r": 1j*wave, "theta": 1j*q, "phi": 0j, "rr": -wave**2,
                   "rtheta": -wave*q, "rphi": 0j, "thetatheta": -q*q, "thetaphi": 0j, "phiphi": 0j}
        a, t = variation_flux(jet, changed, coefficients, parameters["ell_kpc"])
        result.append(-(1j*(wave*a["r"]+q*a["theta"])+wave**2*t["rr"]+2*wave*q*t["rtheta"]+q*q*t["thetatheta"])/(wave**2+q*q))
    actual = even_symbol(jet, coefficients, wave, vertical, parameters["ell_kpc"])
    return float(np.max(abs(actual-np.mean(result, axis=0)))/np.max(abs(actual)))


def limit_controls(jet, parameters, wavelength, height):
    options = parameters | {"ell_kpc": 0.}
    coefficients = action_coefficients(jet, options)
    actual = gravity_kernel(jet, wavelength, options, 0., 128)
    target = coefficients["alpha"]+coefficients["alpha_log"]/2
    _, weights = vertical_quadrature(2*np.pi/wavelength, height, 256)
    nodes, weight = roots_legendre(512)
    direct = np.exp(-(2*np.pi/wavelength[:, None])*height*np.arctanh((nodes+1)/2))@(weight/2)
    newtonian = np.sum(weights, axis=1)
    identity = dict(coefficients, alpha=np.ones_like(target), beta=np.zeros_like(target),
                    alpha_log=np.zeros_like(target), beta_log=np.zeros_like(target), difference=np.zeros_like(target))
    return {"same_variation_flux_relative_error": flux_symbol_control(jet, parameters),
            "pure_newtonian_symbol_error": float(np.max(abs(even_symbol(jet, identity, 2.3, 1.7, parameters["ell_kpc"])-1))),
            "qumond_thin_nu_plus_half_dnu_relative_error": float(np.max(abs(actual-target[:, None])/target[:, None])),
            "newtonian_finite_height_integral_relative_error": float(np.max(abs(newtonian-direct)/direct)),
            "newtonian_thin_kernel_error": float(abs(vertical_quadrature(np.array([1.]), 0., 128)[1].sum()-1)),
            "thin_order_of_limits": "Set ell=0 first, then h=0; the finite-ell thin-sheet limit is not asserted."}
