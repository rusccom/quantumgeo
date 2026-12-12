"""Execute the bounded dynamical recovery plan with an explicit adaptive decision."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import hashlib
from pathlib import Path
import numpy as np

from ngc2403_forward_check.inputs import ROOT, load_context
from ngc2403_noise_check import estimate_noise
from ngc2403_recovery_check.config import OUTPUT, PLAN, SETTINGS, SCOPE
from ngc2403_recovery_check.constraints import geometry_inventory
from ngc2403_recovery_check.fitting import fit_cube
from ngc2403_recovery_check.forward import render
from ngc2403_recovery_check.identifiability import geometry_requirements, profile_inclination
from ngc2403_recovery_check.injection import equality_report, potential_family, truth_parameters
from ngc2403_recovery_check.recovery import ensemble_summary, noisy_recovery, paired_noise_summary
from ngc2403_recovery_check.report import make_plot, save_json, summary, write_csv
from ngc2403_recovery_check.sky import observation_operator
from ngc2403_recovery_check.quadrature import spatial_convergence
from ngc2403_recovery_check.stage import completed_plan, stage_summary


def fingerprints():
    paths = list(Path(__file__).parent.glob("*.py")) + list((ROOT / "ngc2403_noise_check").glob("*.py"))
    paths += [ROOT / "gqumond_kinematics_check/results/spectral_profile_check.npz", ROOT / "gqumond_disk_check/results/nuisance_fit.json"]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def decision(result):
    equality = max(row["max_spectral_difference_noise_units"] for row in result["family"].values())
    blocked = equality < 1e-8 and result["rank"]["physical_rank"] < result["rank"]["physical_parameters_including_inclination"]
    return {"exact_geometry_degeneracy_demonstrated": blocked,
            "next_step": "constrain_geometry_and_intrinsic_shape_before_general_joint_fit" if blocked else "investigate_rank_and_recovery",
            "galaxy_gravity_law_excluded": False,
            "interpretation": "The chosen fluid equations alone are insufficient for unconditional potential recovery. The real-galaxy follow-up requires independent geometry/source constraints and a dynamics model appropriate to its rotation curve."}


def calculate(context, operator, noise):
    truth = truth_parameters(context, operator)
    family = potential_family(truth, context["theory"]["inclination_deg"])
    equality = equality_report(truth, operator, family)
    noiseless, _ = fit_cube(render(truth, operator), operator, noise)
    quadrature = spatial_convergence(context, operator, truth)
    recovery, first = noisy_recovery(context, operator, noise, truth, family)
    result = {"scope": SCOPE, "settings": SETTINGS, "sample_count": len(context["indices"]),
              "noise_model_diagnostics": noise["diagnostics"],
              "truth_observables": truth, "family": equality, "noiseless_recovery": noiseless,
              "quadrature": quadrature, "recovery": recovery, "ensemble": ensemble_summary(recovery), "rank": first["rank"],
              "paired_noise_sensitivity": paired_noise_summary(recovery),
              "inclination_profile": profile_inclination(first["fit"]["parameters"], operator, noise, first["data"]),
              "geometry_requirements": geometry_requirements(truth, family["reference"]["inclination_deg"])}
    return result, {"noiseless_profiles": render(truth, operator), "first_noisy_profiles": first["data"],
                    "sample_indices": context["indices"], "axis_kms": context["axis"]}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_json("plan.json", {"plan": PLAN, "status": "running", "scope": SCOPE})
    context = load_context()
    noise = estimate_noise(context)
    operator = observation_operator(context, noise)
    result, arrays = calculate(context, operator, noise)
    result.update({"decision": decision(result), "source_sha256": fingerprints()})
    save_json("results.json", result)
    save_json("summary.json", summary(result))
    write_csv("inclination_profile.csv", result["inclination_profile"])
    np.savez_compressed(OUTPUT / "spectra.npz", **arrays)
    make_plot(result)
    save_json("stage_summary.json", stage_summary(result))
    save_json("external_constraints.json", geometry_inventory(result))
    save_json("plan.json", completed_plan(result))
    print(result["decision"], flush=True)


if __name__ == "__main__":
    main()
