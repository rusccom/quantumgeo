"""Physical-unit potential profiles and auditable solver diagnostics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_gravity_response.comparison import sample_profiles

OUTPUT = Path(__file__).parent/"results"


def save_json(name, values):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/name).write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def save_profiles(result, name="potential_profiles.csv"):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    values = sample_profiles(result, np.linspace(.1, 30., 1197))
    columns = {"radius_kpc": values["radius_kpc"], "force0_kms2_kpc": values["g0_kms2_kpc"],
               "derivative_force0_kms2_kpc2": values["dg0_dR_kms2_kpc2"], "kappa2_kms2_kpc2": values["kappa2_kms2_kpc2"]}
    for m in (2, 4):
        for part, function in (("real", np.real), ("imag", np.imag)):
            columns[f"potential{m}_{part}_kms2"] = function(values[f"phi{m}_kms2"])
            columns[f"derivative{m}_{part}_kms2_kpc"] = function(values[f"dphi{m}_kms2_kpc"])
    np.savetxt(OUTPUT/name, np.column_stack(list(columns.values())), delimiter=",", header=",".join(columns), comments="")
    return values


def save_arrays(results):
    keys = ("radius_kpc", "g0_kms2_kpc", "phi0_kms2", "phi2_kms2", "dphi2_kms2_kpc", "phi4_kms2", "dphi4_kms2_kpc")
    np.savez_compressed(OUTPUT/"potential_arrays.npz", **{name+"/"+key: result[key] for name, result in results.items() for key in keys})


def figure(result):
    values = sample_profiles(result, np.linspace(.5, 12., 401))
    radius, force = values["radius_kpc"], values["g0_kms2_kpc"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    axes[0].plot(radius, np.sqrt(np.maximum(radius*force, 0)))
    axes[0].set(xlabel="Physical R [kpc]", ylabel="Circular speed [km/s]", title="Same-source GQUMOND m0")
    axes[1].plot(radius, values["phi2_kms2"].real, label="Re Phi2")
    axes[1].plot(radius, values["phi2_kms2"].imag, label="Im Phi2")
    axes[1].set(xlabel="Physical R [kpc]", ylabel="Potential [(km/s)^2]", title="Complex m2, NE azimuth convention")
    axes[1].legend()
    for m in (2, 4):
        axes[2].plot(radius, m*np.abs(values[f"phi{m}_kms2"])/(radius*force), label=f"m={m}")
    axes[2].set(xlabel="Physical R [kpc]", ylabel="Tangential / axisymmetric force", title="Resolved harmonic strengths")
    axes[2].legend()
    fig.savefig(OUTPUT/"source_potential.png", dpi=170)
    plt.close(fig)
