"""Controlled spatial, angular, azimuthal and action-length comparisons."""
import time

from ngc2403_gravity_response.comparison import compare_results, physical_summary
from ngc2403_gravity_response.solver import solve_gravity

KEYS = ("radius_kpc", "g0_kms2_kpc", "phi0_kms2", "phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc", "options")
PRIMARY = {"radial_count": 1801, "max_degree": 192, "angular_count": 384, "azimuth_count": 16}


def run_case(source, settings, name):
    start = time.perf_counter()
    full = solve_gravity(source, settings)
    result = {key: full[key] for key in KEYS}
    record = {"name": name, "settings": result["options"], "seconds": time.perf_counter()-start,
              "physical": physical_summary(result), "local_physical": physical_summary(result, (2., 4.))}
    print({"gravity_case": name, "seconds": record["seconds"], "local_force2_ratio": record["local_physical"]["max_tangential_m2_over_axisymmetric_force"]}, flush=True)
    return result, record


def refinement_record(results, first, second):
    local = compare_results(results[first], results[second], (2., 4.))
    passed = local["max_circular_speed_change_kms"] < .05 and local["phi2_change_relative_to_peak"] < .005
    passed &= local["force2_change_relative_to_peak"] < .01
    return {"from": first, "to": second, "full_domain": compare_results(results[first], results[second]),
            "local_domain": local, "within_local_target": passed}


def grid_cases(source):
    grids = {"exploratory": {}, "radial": {"radial_count": 1801},
             "angular": {"radial_count": 1801, "angular_count": 384}, "primary": PRIMARY,
             "harmonic": PRIMARY | {"max_degree": 320}, "azimuth": PRIMARY | {"azimuth_count": 32},
             "inner": PRIMARY | {"r_min_kpc": 1e-7, "radial_count": 2014},
             "outer": PRIMARY | {"r_max_kpc": 600., "radial_count": 1865}}
    results, records = {}, []
    for name, settings in grids.items():
        results[name], record = run_case(source, settings, name)
        records.append(record)
    pairs = (("exploratory", "radial"), ("radial", "angular"), ("angular", "primary"),
             ("primary", "harmonic"), ("primary", "azimuth"), ("primary", "inner"), ("primary", "outer"))
    return results, records, [refinement_record(results, first, second) for first, second in pairs]


def action_cases(source):
    results, records = {}, []
    for name, length in (("qumond_ell0", 0.), ("screened_ell190pc", .19)):
        results[name], record = run_case(source, PRIMARY | {"ell_kpc": length}, name)
        records.append(record)
    return results, records
