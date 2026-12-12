"""Machine-readable curves and compact comparison figure."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gqumond_disk_check.density_profile import radial_profile, surface_density
from ngc2403_baryon_check.config import OUTPUT


def write_json(name, value):
    def converted(item):
        return item.tolist() if isinstance(item, np.ndarray) else item.item()
    (OUTPUT / name).write_text(json.dumps(value, indent=2, default=converted, allow_nan=False), encoding="utf-8")


def write_curves(samples, runs):
    arrays = {"radius_nominal_kpc": samples}
    for label, row in runs["fine"].items():
        arrays.update({label + "_" + theory + "_nominal_kms": velocity
                       for theory, velocity in row["curves"].items()})
    np.savetxt(OUTPUT / "curves.csv", np.column_stack(list(arrays.values())),
               delimiter=",", header=",".join(arrays), comments="")
    np.savez_compressed(OUTPUT / "curves.npz", **arrays)


def write_components(data, runs):
    observed = data["observations"]
    arrays = {"radius_nominal_kpc": observed["radius_kpc"],
              "sparc_star_unit_ml_kms": observed["disk_kms"], "sparc_gas_kms": observed["gas_kms"]}
    for label, row in runs["fine"].items():
        arrays[label + "_star_unit_ml_kms"] = row["newtonian_star_unit_ml_kms"]
    arrays["reconstructed_gas_kms"] = runs["fine"]["baseline"]["newtonian_gas_kms"]
    np.savetxt(OUTPUT / "newtonian_components.csv", np.column_stack(list(arrays.values())),
               delimiter=",", header=",".join(arrays), comments="")


def plot_profiles(axis, variants):
    radius = np.geomspace(.005, 10, 800)
    for label, component in variants.items():
        profile = radial_profile(component["radius_kpc"], component["surface"])
        axis.loglog(radius, surface_density(radius, profile), label=label)
    axis.set(xlabel="Nominal radius [kpc]", ylabel="Stellar surface luminosity [Lsun/pc2]")
    axis.legend(fontsize=8)


def plot_curves(axis, samples, runs, observations):
    axis.errorbar(observations["radius_kpc"], observations["velocity_kms"],
                  observations["error_kms"], fmt=".", color="black", alpha=.5, label="SPARC")
    for label, row in runs["fine"].items():
        axis.plot(samples, row["curves"]["gqumond"], label=label)
    axis.set(xlim=(0, 5), ylim=(0, 130), xlabel="Nominal radius [kpc]", ylabel="Nominal projected speed [km/s]")
    axis.legend(fontsize=8)


def save_figure(variants, samples, runs, observations):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    plot_profiles(axes[0], variants)
    plot_curves(axes[1], samples, runs, observations)
    figure.suptitle("NGC2403: radial photometry sensitivity at fixed final parameters")
    figure.savefig(OUTPUT / "comparison.png", dpi=160)
    plt.close(figure)
