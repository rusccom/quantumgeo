"""Space-time localization of Cowling truncation errors on exact shared nodes."""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from ngc2403_evolution_check.config import KMS_KPC_TO_MYR, OUTPUT
from ngc2403_evolution_check.dynamics import unpack_state
from ngc2403_evolution_check.run import PATTERNS

PAIRS = ((129, 257), (1025, 2049))


def load_case(nodes, pattern, report):
    name = "cowling_refinement_n"+str(nodes)+"_"+pattern
    path = OUTPUT/(name+".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["cases"][name]["arrays_sha256"]:
        raise ValueError("Cowling trajectory does not match its saved digest")
    with np.load(path) as saved:
        arrays = {key: saved[key] for key in ("radius", "time_myr", "states")}
    arrays["S"] = unpack_state(arrays["states"], nodes)["S"]
    return arrays


def error_field(nodes, pattern, report):
    coarse, fine = [load_case(count, pattern, report) for count in nodes]
    if not np.array_equal(coarse["radius"], fine["radius"][::2]):
        raise ValueError("The error map requires exactly nested radii")
    if not np.array_equal(coarse["time_myr"], fine["time_myr"]):
        raise ValueError("The error map requires identical saved times")
    peak = float(np.max(abs(fine["S"])))
    difference = abs(coarse["S"]-fine["S"][:, ::2])/peak
    return coarse["radius"], coarse["time_myr"], difference


def error_panel(axis, values, title):
    radius, times, error = values
    mask = radius <= 4.5
    pixels = axis.pcolormesh(radius[mask], times, 100*error[:, mask], shading="auto",
                            cmap="magma", norm=LogNorm(vmin=1e-4, vmax=30.), rasterized=True)
    axis.plot(.5+10*KMS_KPC_TO_MYR*times, times, color="#8CE4EB", linestyle="--", linewidth=1)
    axis.axvline(2., color="white", linewidth=.7, alpha=.65)
    axis.set(title=title, xlim=(.5, 4.5), ylim=(0., 300.), xlabel="Radius [kpc]", ylabel="Time [Myr]")
    return pixels


def make_figure(report):
    figure, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True, sharey=True)
    for row, pattern in enumerate(PATTERNS):
        for column, nodes in enumerate(PAIRS):
            title = str(nodes[0])+" → "+str(nodes[1])+r" nodes; $\Omega_p=$"+str(PATTERNS[pattern])
            pixels = error_panel(axes[row, column], error_field(nodes, pattern, report), title)
    figure.subplots_adjust(left=.075, right=.86, bottom=.16, top=.91, hspace=.3, wspace=.12)
    color_axis = figure.add_axes([.89, .2, .018, .6])
    figure.colorbar(pixels, cax=color_axis, label=r"Shared-node $|\Delta S|$ / full fine-grid peak through 300 Myr [%]")
    figure.suptitle("Cowling control: where the fluid-grid error develops", fontsize=16, y=.98)
    figure.text(.5, .945, "J[S] = 0; stellar strength 0.005; same pressure boundaries; pattern speeds in km/s/kpc", ha="center", fontsize=10)
    figure.text(.5, .075, "White line: R = 2 kpc. Dashed cyan: acoustic distance from the inner edge at 10 km/s.", ha="center", fontsize=10)
    figure.text(.5, .05, "The acoustic guide is not a diagnosis of every error. All maps use exact shared nodes, without interpolation.", ha="center", fontsize=10)
    figure.text(.5, .025, "Common 300 Myr normalization differs from the horizon-specific acceptance gates. This is not the full-gravity model.", ha="center", fontsize=9)
    return figure


def run():
    report = json.loads((OUTPUT/"cowling_refinement.json").read_text(encoding="utf-8"))
    if report["status"] != "completed_Cowling_numerical_control":
        raise ValueError("The Cowling refinement must be complete")
    figure = make_figure(report)
    path = OUTPUT/"cowling_error_localization.png"
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)
    print(path, flush=True)


if __name__ == "__main__":
    run()
