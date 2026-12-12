"""Derivative regularization, grid and radial-guide geometry sensitivity."""
from ngc2403_dynamics_check.calculation import calculate
from ngc2403_dynamics_check.inputs import interpolation_record, make_guide, make_profile
from ngc2403_dynamics_check.metrics import grid


def convergence(profile, density):
    records = []
    for resolution in ((96, 128), (192, 256), (384, 512)):
        result = calculate(profile, density, grid(profile, resolution))["summary"]
        records.append({"resolution": resolution, "pattern": result["pattern_minimum"],
                        "diagnostics": result["sound_speed_cases"]["10.0"]})
    return records


def velocity_smoothing(data, solution, density):
    records = []
    for smoothing in (0., .01, .1):
        profile = make_profile(data, solution, smoothing)
        result = calculate(profile, density, grid(profile))["summary"]
        records.append({"interpolation": interpolation_record(profile), "pattern": result["pattern_minimum"],
                        "diagnostics": result["sound_speed_cases"]["10.0"]})
    return records


def density_sensitivity(data, profile):
    records = []
    inclination = data["parameters"]["inclination"]
    for angle in (63., inclination, inclination + 3.):
        for smoothing in (0., .01, .1):
            density = make_guide(data, angle, smoothing)
            result = calculate(profile, density, grid(profile))["summary"]
            records.append({"guide_inclination_deg": angle, "guide_smoothing_lambda_kpc3": smoothing,
                            "diagnostics": result["sound_speed_cases"]["10.0"]})
    return {"scope": "Density-guide inclination only, not a self-consistent alternative geometry/velocity reconstruction. Curl unchanged identically for barotropic pressure.", "records": records}


def all_sensitivity(data, solution, density):
    profile = make_profile(data, solution)
    wide = calculate(profile, density, grid(profile, bounds=(2.18, 4.38)))["summary"]
    return {"grid_convergence": convergence(profile, density),
            "velocity_smoothing": velocity_smoothing(data, solution, density),
            "density_guide": density_sensitivity(data, profile), "wide_domain": wide}
