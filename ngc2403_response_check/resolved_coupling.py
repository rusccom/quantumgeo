"""Only a converged angular series can supply the final weak control."""
import json
import numpy as np

from ngc2403_gravity_response import load_source
from ngc2403_response_check.background import make_background
from ngc2403_response_check.config import BASE, OUTPUT
from ngc2403_response_check.coupling import assess_strength
from ngc2403_response_check.coupling_series import GRIDS
from ngc2403_response_check.reporting import save_solution, write_json
from ngc2403_response_check.solver import solve_response


def reconstructed_candidate(name):
    source = load_source()
    report = json.loads((OUTPUT/("analytic_coupling_"+name+".json")).read_text(encoding="utf-8"))
    with np.load(OUTPUT/("analytic_coupling_"+name+"_candidate.npz")) as saved:
        source["star_surface2_msun_pc2"] = saved["star2"]
        gas2 = saved["gas2"]
        field = {key: saved["linear_"+key] for key in ("radius_kpc", "g0_kms2_kpc", "phi2_kms2", "dphi2_kms2_kpc")}
    solved = solve_response(make_background(source, field, BASE), BASE)
    inside = (source["radius_kpc"] > BASE["inner_kpc"]) & (source["radius_kpc"] < BASE["outer_kpc"])
    work = {"source": source, "inside": inside, "settings": BASE}
    return {"linear_system_converged": report["linear_system_converged"], "workspace": work,
            "solved": solved, "linear_field": field, "gas2": gas2}, report


def save_weak(result, assessment, factor):
    source, field = result["workspace"]["source"], result["linear_field"]
    arrays = {"radius_kpc": source["radius_kpc"], "gas2": factor*result["gas2"],
              "star2": factor*source["star_surface2_msun_pc2"]}
    arrays.update({"linear_"+key: value*(factor if "phi2" in key else 1) for key, value in field.items()})
    np.savez_compressed(OUTPUT/"resolved_weak_candidate.npz", **arrays)
    if "field" in assessment:
        keys = ("radius_kpc", "g0_kms2_kpc", "phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc")
        np.savez_compressed(OUTPUT/"resolved_weak_fullfield.npz", **{key: assessment["field"][key] for key in keys})
        save_solution("resolved_weak_control", assessment["solved"])


def serialized_assessment(assessment):
    return {key: value for key, value in assessment.items() if key not in ("field", "solved", "source")}


def main():
    convergence = json.loads((OUTPUT/"analytic_coupling_convergence.json").read_text(encoding="utf-8"))
    if not convergence["final_selected_comparison_pass"]:
        raise ValueError("The angular series has not passed its response convergence targets")
    name = convergence["cases"][-1]
    result, candidate = reconstructed_candidate(name)
    weak, measured = assess_strength(result, .1, GRIDS[name]), assess_strength(result, 20., GRIDS[name])
    save_weak(result, weak, .1)
    report = {"resolution_case": name, "source_sha256": candidate["source_sha256"], "angular_resolution_pass": True,
              "formal_stellar_m2_strength": .05, "weak_stellar_m2_strength": .005,
              "formal_linear_density_residual": candidate["density_residual"],
              "weak": serialized_assessment(weak), "measured_strength": serialized_assessment(measured),
              "scope": "Fixed geometry, static pattern and finite-annulus primary boundary. Strength0.005 is an artificial method control; no amplitudes are chosen by fitting the observed velocities."}
    write_json("resolved_coupling.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
