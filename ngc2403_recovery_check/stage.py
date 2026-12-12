"""Combine completed branches and record why the next inference stage changes."""
import hashlib
import json

from ngc2403_forward_check.inputs import ROOT
from ngc2403_recovery_check.config import PLAN
from ngc2403_recovery_check.constraints import geometry_inventory


def linked_result(feature, filename):
    path = ROOT / feature / "results" / filename
    return json.loads(path.read_text(encoding="utf-8")), {"path": str(path.relative_to(ROOT)),
                                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def completed_plan(result):
    checks = ["Euler and continuity verified analytically and numerically",
              "Actual-cube noise measured; PSD covariance scenarios and empirical limitations retained",
              "Noiseless recovery and spatial quadrature passed; finite noise ensemble reported without a precise coverage claim",
              "Exact unknown-geometry null direction demonstrated; independent-geometry sensitivity quantified",
              "Real fitted profiles checked for necessary conservative-force and conditional continuity consistency",
              "General joint inference deferred in favor of independent geometry and source-constrained dynamics"]
    return {"status": "completed_with_adaptive_decision", "steps": [step | {"status": "completed", "outcome": check}
            for step, check in zip(PLAN, checks)], "decision": result["decision"],
            "limit": "This completes a bounded identifiability experiment and dynamical audit, not a proof or exclusion of GQUMOND."}


def stage_summary(result):
    noise, noise_source = linked_result("ngc2403_noise_check", "results.json")
    dynamics, dynamics_source = linked_result("ngc2403_dynamics_check", "summary.json")
    primary = noise["models"]["empirical_separable"]
    return {"plan": completed_plan(result), "source_artifacts": [noise_source, dynamics_source],
            "recovery": {"family": result["family"], "ensemble": result["ensemble"], "rank": result["rank"],
                         "paired_noise_sensitivity": result["paired_noise_sensitivity"]},
            "real_noise": {"median_mad_jy_beam": noise["noise_jy_beam_quantiles"][2],
                           "normalized_std": primary["normalized_std"], "spatial": primary["spatial"],
                           "observed_tail_fraction_abs_gt3": primary["tail_fraction_abs_gt3"],
                           "gaussian_tail_fraction_abs_gt3": primary["standard_gaussian_tail_fraction_abs_gt3"]},
            "real_fitted_flow_diagnostics": dynamics,
            "existing_geometry_information": geometry_inventory(result),
            "next_required_constraints": ["Independent inclination/PA and allowed intrinsic gas/stellar asymmetry with uncertainties",
                                          "Nonaxisymmetric forcing constrained by the mass map, plus an explicit pressure and pattern model",
                                          "Conservation-law solutions used to predict both density and spectra before any general gravity refit"],
            "decision_scope": "The analytic counterexample is not NGC2403's mass model. The real-flow residuals concern particular fitted fields, without derivative uncertainties. Neither result excludes a gravity law."}
