"""Independent action-field calculations against smooth analytic solutions."""
import json
from pathlib import Path

import numpy as np

from gqumond_disk_check.action_field import disk_forces, flux_moments, weak_force
from gqumond_disk_check.analytic_models import spherical_jet
from gqumond_disk_check.multipoles import angular_grid
from gqumond_screening_check.galaxy_response import plummer_jet, spherical_boost
from gqumond_screening_check.response import response


def quadrupole_profile(radius):
    q, e = radius * radius, np.exp(-radius * radius)
    return q * e, 2 * radius * (1 - q) * e, (2 - 10 * q + 4 * q * q) * e


def tensor_jet(radius, angular, kind):
    h, hp, hpp = [value[:, None] for value in quadrupole_profile(radius)]
    p, pt = angular["P"][1], angular["Pt"][1]
    r = radius[:, None]
    zero = np.zeros((len(radius), len(angular["cosine"])))
    result = {"p_r": zero, "p_theta": zero, "H_rtheta": zero}
    result.update({key: h * p for key in ("H_rr", "H_thetatheta", "H_phiphi")})
    if kind == "hessian":
        result.update({"H_rr": hpp * p, "H_rtheta": (hp / r - h / r ** 2) * pt,
                       "H_thetatheta": hp / r * p + h / r ** 2 * angular["Ptt"][1],
                       "H_phiphi": hp / r * p + h / r ** 2 * angular["cotPt"][1]})
    return result


def tensor_reference(radius, kind):
    if kind == "isotropic":
        return quadrupole_profile(radius)[1] / 2
    r = radius
    return -(28 * r - 44 * r ** 3 + 8 * r ** 5) * np.exp(-r * r) / 2


def error_metrics(radius, actual, expected):
    mask = (radius >= .03) & (radius <= 10)
    difference = actual[mask] - expected[mask]
    return {"max_absolute_error": float(np.max(np.abs(difference))),
            "max_error_over_peak_reference": float(np.max(np.abs(difference))
                                                   / np.max(np.abs(expected[mask])))}


def tensor_case(kind, radial_count):
    radius = np.geomspace(1e-5, 1e3, radial_count)
    angular = angular_grid(8, 32)
    jet = tensor_jet(radius, angular, kind)
    moments = flux_moments(jet, (0., 1.), angular)
    actual = weak_force(radius, moments, angular)
    return {"kind": kind, "radial_count": radial_count,
            **error_metrics(radius, actual, tensor_reference(radius, kind))}


def plummer_case(ell, radial_count):
    radius = np.geomspace(1e-5, 1e3, radial_count)
    angular = angular_grid(8, 16)
    model = {"mass": 1., "radial_scale": 0., "vertical_scale": 1., "G": 1.}
    jet = spherical_jet(radius[:, None], angular["cosine"][None, :], model)
    result = disk_forces(radius, jet, angular, {"a0": 1., "ell": ell})
    radial = plummer_jet(radius, 1., 1.)
    baseline = radial[0] * (1 + response(radial[0])[0])
    screened = radial[0] * spherical_boost(radial, radius, ell, 1.)
    return {"ell_over_scale": ell, "radial_count": radial_count,
            "qumond": error_metrics(radius, result["qumond"], baseline),
            "screened_delta": error_metrics(radius, result["delta"], screened - baseline)}


def weak_benchmarks():
    tensors = [tensor_case(kind, count) for kind in ("isotropic", "hessian")
               for count in (1001, 2001, 4001)]
    plummer = [plummer_case(ell, count) for ell in (.1, .001, .0001)
               for count in (1001, 2001, 4001)]
    return {"normalization": "G=M=a0=Plummer scale=1; radial force=positive potential gradient",
            "comparison_radius_range": [.03, 10], "tensor_scalar": "chi=r^2*exp(-r^2)*P_2(cos(theta))",
            "tensor_exact_solutions": {"isotropic": "T=chi I implies delta_Phi=-chi",
                                       "hessian": "T=Hessian(chi) implies delta_Phi=-Laplacian(chi)"},
            "scope": "Analytic field-equation benchmarks, not observational fits",
            "tensor_cases": tensors, "plummer_cases": plummer}


def save_benchmarks():
    result = weak_benchmarks()
    destination = Path(__file__).parent / "results" / "weak_validation.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(save_benchmarks(), indent=2))
