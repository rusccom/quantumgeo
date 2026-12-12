"""Independent analytic and Newtonian controls of the gas-height receiver."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_gravity_response.receiver import prepare_receiver, project_receiver

RADIUS = np.array([.5, .75, 1.25, 2., 4., 6.])
HEIGHT = .19724576426847062
ORDERS = (16, 32, 64, 128)
TARGETS = {"analytic_relative": 1e-6, "height_moment_relative": 1e-6,
           "vertical_refinement_relative": 1e-6, "gradient_relative": 1e-6, "thin_relative": 1e-8}
CASES = (("constant_m0", 0, 0, 1., 1.), ("height_m0", 0, 2, 2., 1.),
         ("solid_m2", 2, 2, 1/3, .6+.8j), ("height_m2", 2, 4, 2/15, .6+.8j),
         ("solid_m4", 4, 4, 1/105, .8-.6j), ("height_m4", 4, 6, 2/945, .8-.6j),
         ("plummer_m0", 0, 0, 1., 1.), ("quadrupole_m2", 2, 2, 1/3, .6+.8j))


def code_hashes():
    folder = Path(__file__).resolve().parents[1]/"ngc2403_gravity_response"
    paths = sorted(folder.glob("receiver*.py"))+[Path(__file__)]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def field(case, radial):
    name, mode, degree, coefficient, phase = case
    angular = {"m": mode, "degree": np.arange(mode, degree+1, 2)}
    potential = np.zeros((len(radial), len(angular["degree"])), complex)
    first = potential.copy()
    potential[:, -1] = phase*coefficient*radial**degree
    first[:, -1] = phase*coefficient*degree*radial**(degree-1)
    if name == "plummer_m0":
        potential[:, 0] = -1/np.sqrt(radial**2+.35**2)
        first[:, 0] = radial/(radial**2+.35**2)**1.5
    if name == "quadrupole_m2":
        potential[:, -1] = phase*coefficient/radial**3
        first[:, -1] = -3*phase*coefficient/radial**4
    return angular, {"potential_coefficients": potential, "first_coefficients": first}


def sech_squared(value):
    exponential = np.exp(-2*abs(value))
    return 4*exponential/(1+exponential)**2


def plummer_integral(radius, height, power):
    factor = -1. if power == 1 else radius
    integrand = lambda t: sech_squared(t)*factor/(radius**2+(height*t)**2+.35**2)**(power/2)
    return quad(integrand, 0., np.inf, epsabs=2e-13, epsrel=2e-13, limit=300)


def quadrupole_integral(radius, height, gradient):
    def integrand(t):
        spherical2 = radius**2+(height*t)**2
        value = 2*radius/spherical2**2.5-5*radius**3/spherical2**3.5 if gradient else radius**2/spherical2**2.5
        return sech_squared(t)*value
    return quad(integrand, 0., np.inf, epsabs=2e-13, epsrel=2e-13, limit=300)


def exact_field(case, radius, height):
    name, mode, degree, _, phase = case
    if name == "plummer_m0":
        return {key: np.array([plummer_integral(r, height, power)[0] for r in radius])
                for key, power in (("potential", 1), ("first", 3))}
    if name == "quadrupole_m2":
        return {key: phase*np.array([quadrupole_integral(r, height, gradient)[0] for r in radius])
                for key, gradient in (("potential", False), ("first", True))}
    potential, first = radius**mode, mode*radius**(mode-1)
    if degree == mode+2:
        moment = np.pi**2*height**2/12
        potential = radius**mode*((2*mode+2)*moment-radius**2)
        first = mode*(2*mode+2)*moment*radius**(mode-1)-(mode+2)*radius**(mode+1)
    return {"potential": phase*potential, "first": phase*first}


def evaluate(case, radius, height, order=64):
    radial = np.linspace(.05, 9., 8951)
    angular, solution = field(case, radial)
    receiver = prepare_receiver(radial, angular, radius, height, order)
    return project_receiver(solution, receiver), receiver


def relative_difference(first, second):
    scale = float(np.max(abs(second)))
    return float(np.max(abs(first-second))/(scale if scale else 1.))


def field_errors(calculated, reference):
    return {key: relative_difference(calculated[key], reference[key]) for key in ("potential", "first")}


def receiver_metadata(receiver):
    keys = ("quadrature", "order", "height_extent", "omitted_weight", "quadrature_weight_sum", "height_kpc")
    return {key: receiver[key] for key in keys}


def case_record(case, arrays):
    reference, profiles, metadata = exact_field(case, RADIUS, HEIGHT), {}, {}
    arrays[case[0]+"__exact_potential"], arrays[case[0]+"__exact_first"] = reference.values()
    for order in ORDERS:
        profiles[order], receiver = evaluate(case, RADIUS, HEIGHT, order)
        metadata[str(order)] = receiver_metadata(receiver)
        arrays.update({case[0]+"__q"+str(order)+"__"+key: value for key, value in profiles[order].items()})
    return {"errors_against_independent_reference": {str(order): field_errors(value, reference) for order, value in profiles.items()},
            "refinement_32_to64": field_errors(profiles[32], profiles[64]),
            "refinement_64_to128": field_errors(profiles[64], profiles[128]), "receiver": metadata,
            "phase": [float(np.real(case[4])), float(np.imag(case[4]))]}


def isolated_moment(arrays):
    exact = np.pi**2/12
    result = {}
    for order in ORDERS:
        inferred = (arrays["height_m0__q"+str(order)+"__potential"].real+RADIUS**2)/(2*HEIGHT**2)
        result[str(order)] = {"inferred_dimensionless_second_moment": inferred.tolist(),
                              "maximum_relative_error": float(np.max(abs(inferred/exact-1)))}
    return {"exact_dimensionless_second_moment": exact, "orders": result,
            "scope": "Subtract the known radial term before normalization, so a large R² potential cannot hide a wrong height moment."}


def derivative_record(case):
    step = 1e-4
    samples = {index: evaluate(case, RADIUS+index*step, HEIGHT)[0]["potential"] for index in (-2, -1, 1, 2)}
    numerical = (samples[-2]-8*samples[-1]+8*samples[1]-samples[2])/(12*step)
    projected = evaluate(case, RADIUS, HEIGHT)[0]["first"]
    return {"step_kpc": step, "relative_difference": relative_difference(numerical, projected),
            "method": "Five-point centered derivative of the actual projected potential; the independent polynomial/Plummer gradients are checked separately."}


def thin_record(case):
    calculated, _ = evaluate(case, RADIUS, 1e-7)
    reference = exact_field(case, RADIUS, 0.)
    return {"height_kpc": 1e-7, "relative_errors": field_errors(calculated, reference)}


def tail_record():
    extent = 20.
    exponential = np.exp(-2*extent)
    moment_bound = exponential*(2*extent**2+2*extent+1)
    mass = 2*exponential/(1+exponential)
    return {"height_extent": extent, "exact_omitted_mass": mass,
            "dimensionless_second_moment_tail_upper_bound": moment_bound,
            "Plummer_potential_tail_absolute_bound": float(mass/np.sqrt(RADIUS[0]**2+.35**2)),
            "Plummer_first_tail_absolute_bound": float(mass*max(RADIUS/(RADIUS**2+.35**2)**1.5)),
            "quadrupole_potential_tail_absolute_bound": float(mass/RADIUS[0]**3),
            "quadrupole_first_tail_absolute_bound": float(7*mass/RADIUS[0]**4),
            "derivation": "For t>=T, sech²(t)<=4 exp(-2t), hence integral_T^infinity t²sech²(t)dt <= exp(-2T)(2T²+2T+1). Plummer magnitudes decrease with |z|, so mass times their z=0 maxima bounds the omitted tail.",
            "scope": "These bounds apply to the manufactured polynomials, Plummer and exterior quadrupole fields; omitted mass alone is not a universal GQ force bound. Quadrupole absolute values are bounded by Rmin^-3 and 7 Rmin^-4 respectively."}


def validation(cases, moments, derivatives, thin):
    analytic = max(value for case in cases.values() for value in case["errors_against_independent_reference"]["64"].values())
    refinement = max(value for case in cases.values() for value in case["refinement_64_to128"].values())
    gradient = max(case["relative_difference"] for case in derivatives.values())
    thin_error = max(value for case in thin.values() for value in case["relative_errors"].values())
    maximum = {"analytic_relative": analytic, "height_moment_relative": moments["orders"]["64"]["maximum_relative_error"],
               "vertical_refinement_relative": refinement, "gradient_relative": gradient, "thin_relative": thin_error}
    checks = {key: value <= TARGETS[key] for key, value in maximum.items()}
    return {"targets_prespecified": TARGETS, "maximum_errors": maximum, "checks": checks, "all_pass": all(checks.values()),
            "accepted_order_for_these_controls": 64 if all(checks.values()) else None,
            "normalization": "Maximum absolute field error divided by the reference peak across the declared radii; a zero reference derivative uses absolute error in the manufactured units. The isolated height moment is normalized independently."}


def save_report(report, arrays):
    path = OUTPUT/"height_receiver_controls.npz"
    np.savez_compressed(path, **arrays)
    report["arrays_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report["code_sha256_at_save"] = code_hashes()
    report["implementation_unchanged_during_run"] = report["code_sha256_at_start"] == report["code_sha256_at_save"]
    report["validation"]["all_pass"] &= report["implementation_unchanged_during_run"]
    if not report["validation"]["all_pass"]:
        report["validation"]["accepted_order_for_these_controls"] = None
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def run():
    started, initial = perf_counter(), code_hashes()
    arrays = {"radius_kpc": RADIUS, "height_kpc": np.asarray(HEIGHT)}
    cases = {case[0]: case_record(case, arrays) for case in CASES}
    moments, derivatives = isolated_moment(arrays), {case[0]: derivative_record(case) for case in CASES}
    thin = {case[0]: thin_record(case) for case in CASES}
    report = {"status": "completed_independent_height_receiver_controls", "code_sha256_at_start": initial,
              "cases": cases, "isolated_second_moment": moments, "potential_gradient": derivatives,
              "thin_height_limit": thin, "tail_bounds": tail_record(), "validation": validation(cases, moments, derivatives, thin),
              "runtime_seconds": perf_counter()-started, "physical_hypothesis_validated": False,
              "analytic_fields": "r^m P_m^m/(2m-1)!!=R^m; 2r^(m+2)P_(m+2)^m/(2m+1)!!=R^m[(2m+2)z²-R²] for even m=0,2,4. Sech²(z/h)/(2h) has <z²>=pi²h²/12. Unit complex phases exercise both harmonic quadratures.",
              "scope": "Production receiver on analytic harmonic fields, an isolated Newtonian Plummer potential with a=.35kpc and GM=1, and an exterior m2 quadrupole Phi=phase R²/(R²+z²)^(5/2). Newtonian references use independent adaptive integration over all z/h. This does not validate GQ gravity, source resolution, live vertical dynamics, or a galaxy model.",
              "documentation": ["https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicHermiteSpline.html", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.roots_legendre.html"],
              "context7": "Unavailable in tool inventory; official SciPy CubicHermiteSpline, quad and roots_legendre documentation consulted."}
    save_report(report, arrays)
    print(json.dumps(report["validation"]), flush=True)
    return report


if __name__ == "__main__":
    run()
