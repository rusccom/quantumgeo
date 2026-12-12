"""Scientific identity and derivative diagnostics, recorded as numerical results."""
import numpy as np
from scipy.interpolate import BSpline

from ngc2403_dynamics_check.fields import dynamics, evaluate, velocity_jet
from ngc2403_dynamics_check.metrics import grid


def linear_spline(slope):
    knots = np.r_[np.repeat(1., 4), np.repeat(6., 4)]
    return BSpline(knots, slope * np.linspace(1., 6., 4), 3, extrapolate=False)


def analytic_controls(profile):
    circular = profile | {"A": linear_spline(0.), "T": linear_spline(0.)}
    ellipse = {"V": linear_spline(35.), "A": linear_spline(3.), "T": linear_spline(3.),
               "phase": .31, "distance_ratio": 1.}
    mesh = grid(profile)
    output = {}
    for name, model in (("circular", circular), ("linear_elliptical", ellipse)):
        jet = velocity_jet(mesh["radius"], mesh["theta"], model)
        field = dynamics(jet, 0., 0., 0.)
        expected = -1216 * mesh["radius"] if name == "linear_elliptical" else -jet["gravity_scale"]
        output[name] = {"curl_max_abs": float(np.max(np.abs(field["curl"]))),
                        "continuity_max_abs": float(np.max(np.abs(field["continuity_per_density"]))),
                        "radial_force_error_max_abs": float(np.max(np.abs(field["g_R"] - expected))),
                        "azimuthal_force_max_abs": float(np.max(np.abs(field["g_phi"])))}
    return {"definition": "Circular arbitrary V(R), and Cartesian v=(-38*y,32*x) rotated by phi: acceleration=-1216*(x,y); uniform density.", "records": output}


def finite_curl(profile, density, coordinates, settings, step):
    radius, theta = coordinates
    plus_r = evaluate(profile, density, (radius + step, theta), settings)[1]
    minus_r = evaluate(profile, density, (radius - step, theta), settings)[1]
    plus_t = evaluate(profile, density, (radius, theta + step), settings)[1]
    minus_t = evaluate(profile, density, (radius, theta - step), settings)[1]
    radial = ((radius + step) * plus_r["g_phi"] - (radius - step) * minus_r["g_phi"]) / (2 * step * radius)
    angular = (plus_t["g_R"] - minus_t["g_R"]) / (2 * step * radius)
    return radial - angular


def derivative_check(profile, density, omega):
    radius = np.linspace(2.35, 3.95, 17) * profile["distance_ratio"]
    theta = .13 + np.arange(17) * .371
    rows = []
    for cs in (8., 10., 12.):
        settings = {"pattern_speed": omega, "sound_speed": cs}
        jet, exact = evaluate(profile, density, (radius, theta), settings)
        for step in (1e-3, 5e-4, 2.5e-4):
            measured = finite_curl(profile, density, (radius, theta), settings, step)
            rows.append({"cs_kms": cs, "radial_step_kpc": step, "angular_step_rad": step,
                         "max_abs_curl_error_kms2_kpc2": float(np.max(np.abs(measured - exact["curl"]))),
                         "max_normalized_curl_error": float(np.max(np.abs((measured - exact["curl"]) / jet["curl_scale"])))})
    return {"method": "Independent centered differences of the reconstructed polar force, including pressure; analytic velocity/vorticity derivatives used only in the comparison target.", "records": rows}
