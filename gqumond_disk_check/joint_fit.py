"""A shared-a0 pilot fit: the same three fixed baryon reconstructions and ell."""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import least_squares
from gqumond_disk_check.action_field import qumond_force
from gqumond_disk_check.data_loader import GALAXIES
from gqumond_disk_check.disk_model import at_observations, build_model, combined_jet
from gqumond_disk_check.evaluation import model_data, predict
from gqumond_disk_check.run import OUTPUT, save_json, solar_parameters
from gqumond_disk_check.scans import default_settings
from gqumond_screening_check.parameters import load_parameters
from gqumond_screening_check.screened_quadrupole import prediction
from qumond_efe_check.quadrupole import newtonian_external


def fit_parameters(scale):
    original = solar_parameters()
    return original | {"a0": original["a0"] * scale * 1e-10 / original["a0_m_s2"],
                       "a0_m_s2": scale * 1e-10, "a0_fitted": True}


def contexts(settings):
    data = [model_data(name) for name in GALAXIES]
    return [(item, build_model(item, settings)) for item in data]


def residual_block(values, context, screened):
    scale, ml = values
    data, model = context
    parameters = fit_parameters(scale)
    if screened:
        velocity = predict(model, data, parameters, ml)["screened_km_s"]
    else:
        force = qumond_force(model["radius"], combined_jet(model, ml), model["angular"], parameters["a0"])
        velocity = at_observations(model, force, data["observations"]["radius_kpc"])
    return (velocity - data["observations"]["velocity_kms"]) / data["observations"]["error_kms"]


def residuals(values, context, screened=False):
    return np.concatenate([residual_block((values[0], values[index + 1]), item, screened)
                           for index, item in enumerate(context)])


def optimize(context, initial, screened=False):
    result = least_squares(residuals, initial, args=(context, screened), x_scale="jac",
                           bounds=([0.3, 0.1, 0.1, 0.1], [3.0, 1.0, 1.0, 1.0]),
                           diff_step=1e-4, ftol=1e-7, xtol=1e-7, gtol=1e-5, max_nfev=40)
    print({"screened": screened, "parameters": result.x.tolist(), "chi2": 2 * result.cost,
           "success": result.success, "evaluations": result.nfev}, flush=True)
    return result


def updated_solar(scale):
    parameters = load_parameters()
    parameters["a0_m_s2"] = scale * 1e-10
    parameters["r_mond_m"] = np.sqrt(parameters["solar_gm_m3_s2"] / parameters["a0_m_s2"])
    parameters["eN"] = float(newtonian_external(parameters["g_external_m_s2"] / parameters["a0_m_s2"]))
    return {"parameters": parameters, "screened": prediction(0.1, parameters),
            "unscreened": prediction(0.0, parameters), "cassini_upper_3sigma_s2": 7e-27}


def galaxy_output(context, parameters, ml):
    data, model = context
    return {"name": data["metadata"]["name"], "observations": data["observations"],
            "metadata": data["metadata"], "fit": predict(model, data, parameters, ml),
            "fixed": predict(model, data, parameters, 0.5)}


def optimizer_record(fit):
    return {"values": fit.x, "success": bool(fit.success), "chi2": float(2 * fit.cost),
            "optimality": float(fit.optimality), "active_bounds": fit.active_mask,
            "function_evaluations": int(fit.nfev), "message": fit.message}


def main():
    coarse = default_settings() | {"radial_count": 1001, "max_degree": 256, "angular_count": 512}
    context = contexts(coarse)
    first = optimize(context, [1.0, 0.3, 0.9, 0.6])
    del context
    context = contexts(default_settings())
    second = optimize(context, first.x)
    exact = optimize(context, second.x, True)
    parameters = fit_parameters(exact.x[0])
    galaxies = [galaxy_output(item, parameters, exact.x[index + 1]) for index, item in enumerate(context)]
    result = {"parameters": parameters, "galaxies": galaxies, "coarse_fit": optimizer_record(first),
              "qumond_fit": optimizer_record(second), "screened_fit": optimizer_record(exact),
              "solar": updated_solar(exact.x[0]), "scope": "Three-galaxy conditional pilot fit; fixed D, inclination, gas, geometry and ell; no joint nuisance posterior or full SPARC fit"}
    save_json(OUTPUT / "joint_fit.json", result)
    from gqumond_disk_check.plot_results import make_figure
    make_figure(result, OUTPUT / "joint_fit_comparison.png")


if __name__ == "__main__":
    main()
