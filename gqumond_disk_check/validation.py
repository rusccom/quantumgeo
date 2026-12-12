"""Numerical convergence calculations against exact smooth potential-density pairs."""
import json
from pathlib import Path

import numpy as np

from gqumond_disk_check.analytic_models import spherical_jet
from gqumond_disk_check.multipoles import angular_grid, midplane_force, poisson, potential_jet


def tensor_norm(field):
    square = sum(field[key] ** 2 for key in ("H_rr", "H_thetatheta", "H_phiphi"))
    return np.sqrt(square + 2 * field["H_rtheta"] ** 2)


def tensor_error(actual, exact):
    names = ("H_rr", "H_rtheta", "H_thetatheta", "H_phiphi")
    difference = {key: actual[key] - exact[key] for key in names}
    return tensor_norm(difference) / tensor_norm(exact)


def benchmark_fields(radius, model, angular):
    exact = spherical_jet(radius[:, None], angular["cosine"][None, :], model)
    source = 4 * np.pi * model.get("G", 1) * exact["density"]
    coefficients = poisson(radius, source, angular)
    calculated = potential_jet(radius, coefficients, angular)
    force_exact = spherical_jet(radius, np.zeros_like(radius), model)["p_r"]
    force = midplane_force(radius, coefficients, angular)
    repaired = dict(calculated)
    repaired["H_thetatheta"] = source - calculated["H_rr"] - calculated["H_phiphi"]
    return {"force_error": np.abs(force / force_exact - 1),
            "H_error": tensor_error(calculated, exact),
            "H_trace_identity_error": tensor_error(repaired, exact)}


def zone_errors(radius, errors):
    rows = []
    for low, high in ((.1, 1), (1, 3), (3, 10)):
        mask = (radius >= low) & (radius <= high)
        row = {"radius_min": low, "radius_max": high}
        row.update({key: float(np.max(value[mask])) for key, value in errors.items()})
        rows.append(row)
    return rows


def newtonian_case(model, max_degree, radial_count):
    radius = np.geomspace(1e-5, 1e4, radial_count)
    angular = angular_grid(max_degree, max(32, max_degree * 2))
    errors = benchmark_fields(radius, model, angular)
    return {"model": model, "max_degree": max_degree, "radial_count": radial_count,
            "positive_angle_count": len(angular["cosine"]),
            "errors": zone_errors(radius, errors)}


def newtonian_benchmarks():
    model = {"mass": 1., "radial_scale": 1., "vertical_scale": .1, "G": 1.}
    cases = [newtonian_case(model, degree, 1001) for degree in (64, 128, 256, 512, 1024)]
    cases.append(newtonian_case(model, 256, 2001))
    cases.append(newtonian_case(dict(model, radial_scale=0.), 0, 1001))
    return cases


def save_benchmarks():
    result = {"reference": "https://doi.org/10.1093/pasj/27.4.533",
              "comparison": "Exact Miyamoto-Nagai density, force and Hessian; G=1",
              "tensor_norm": "Frobenius; symmetric off-diagonal counted twice",
              "cases": newtonian_benchmarks()}
    destination = Path(__file__).parent / "results" / "newtonian_validation.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(save_benchmarks(), indent=2))
