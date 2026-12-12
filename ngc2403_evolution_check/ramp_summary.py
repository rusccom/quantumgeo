"""A chosen source-growth time cannot become an inferred galactic lifetime."""
import json
import numpy as np

from ngc2403_evolution_check.config import OUTPUT
from ngc2403_evolution_check.diagnostics import first_crossing


def ramp_record(nodes, suffix):
    name = "evolution_n"+str(nodes)+"_outer12p0_tw_sensitivity"+suffix
    metadata = json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))
    factor = 1/metadata["settings"]["stellar_strength"]
    with np.load(OUTPUT/(name+".npz")) as saved:
        time = saved["time_myr"]
        density, velocity = factor*saved["max_density_fraction"], factor*saved["max_velocity_fraction"]
    return {"ramp_myr": metadata["settings"]["ramp_myr"], "pattern_kms_kpc": metadata["pattern_kms_kpc"],
            "formal_measured_density_gate": first_crossing(time, density, .3),
            "formal_measured_component_velocity_gate": first_crossing(time, velocity, .2),
            "scope": "Exact linear scaling of the artificial control, used only to locate necessary amplitude failures. It is not an evolved nonlinear measured galaxy."}


def main():
    record = {"radial_nodes": 257, "cases": [ramp_record(257, suffix) for suffix in ("_ramp25p0", "", "_ramp100p0")],
              "conclusion": "These gate times depend on a prescribed source-growth history and zero initial perturbation, not measured ages or pattern lifetimes. Full-equation residual and spatial convergence are separate requirements."}
    (OUTPUT/"ramp_sensitivity.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
