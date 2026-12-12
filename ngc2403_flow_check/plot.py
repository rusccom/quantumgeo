"""Export the in-sample and angular-heldout prediction comparison."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw_prediction(axes, models):
    positions = np.arange(len(models))
    for shift, offset, label in ((-.25, None, "In sample"), (0., "0", "Held out: origin 0 deg"),
                                  (.25, "2", "Held out: origin 30 deg")):
        items = [item if offset is None else item["cross_validation"][offset] for item in models.values()]
        values = [item["gaussian"]["weighted_los_rms_kms"] for item in items]
        axes.bar(positions + shift, values, width=.24, label=label)
    axes.set_xticks(positions, [name.replace("_", "\n") for name in models], fontsize=9)
    axes.set_ylabel("Sector-balanced LOS RMS [km/s]")
    axes.margins(y=.22)
    axes.legend(fontsize=8)


def draw_rings(axes, models):
    for name in ("fixed_circular", "circular_control", "fixed_harmonic", "harmonic_control"):
        rows = models[name]["gaussian"]["rings"]
        axes.plot([row["radius_nominal_kpc"] for row in rows],
                  [row["model_minus_observed_c1_kms"] for row in rows], "o-", label=name.replace("_", " "))
    axes.axhline(0, color="0.4", linewidth=.8)
    axes.set_xlabel("Nominal radius at 3.16 Mpc [kpc]")
    axes.set_ylabel("In-sample ring c1 residual [km/s]")
    axes.legend(fontsize=8)


def make_plot(result, path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    draw_prediction(axes[0], result["models"])
    draw_rings(axes[1], result["models"])
    axes[0].set_title("NGC2403: matched beam/channel spectra, same 783 positions")
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    fig.supxlabel("Conditional kinematic comparison; RMS is not a significance or gravity-identification statistic", fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)
