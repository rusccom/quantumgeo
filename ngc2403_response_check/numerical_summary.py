"""Separate formal-amplitude checks from accuracy of the physical weak control."""
import json

from ngc2403_response_check.config import OUTPUT
from ngc2403_response_check.reporting import write_json


def read(name):
    return json.loads((OUTPUT/name).read_text(encoding="utf-8"))


def weak_check(record):
    changes = {key: .1*value for key, value in record["max_complex_amplitude_change"].items()}
    relative = record["density_change_over_refined_peak"]
    return {"domain_kpc": record["domain_kpc"], "weak_absolute_changes": changes,
            "density_change_over_refined_peak": relative,
            "passes": max(changes["U"], changes["V"]) < .05 and relative < .01,
            "formal_strength005_velocity_target_pass": record["within_selected_targets"]}


def main():
    angular = read("analytic_coupling_convergence.json")["pairs"][-1]
    radial, source = read("resolved_radial_check.json"), read("analytic_coupling_source_grid.json")
    comparisons = {"angular": angular, "radial": radial, "source_grid": source["comparison"]}
    checks = {name: {domain: weak_check(record[domain]) for domain in ("selected", "whole")}
              for name, record in comparisons.items()}
    passed = all(value["passes"] for record in checks.values() for value in record.values())
    report = {"weak_control_pass": passed, "formal_strength": .05, "weak_strength": .005, "linear_scale": .1,
              "targets": {"weak_velocity_change_kms": .05, "relative_density_change": .01}, "checks": checks,
              "source_invariance": source["source_invariance"],
              "scope": "Exact linear scaling to the stated artificial0.005 control. Formal0.05 whole-domain velocity targets fail for radial/source refinement and are retained explicitly; selected-region targets pass. No assertion of physical validity of the formal response or a continuum theorem."}
    write_json("resolved_numerics.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
