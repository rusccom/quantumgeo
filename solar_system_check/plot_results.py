"""Export the radial-precession comparison as a standalone scientific figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw_predictions(ax, predictions, names):
    styles = (("dt", "#c43c39", "o", "Delta T"),
              ("full_t", "#176c87", "s", "Full T"))
    for model, color, marker, label in styles:
        values = {r["planet"]: abs(r["precession_mas_cy"])
                  for r in predictions if r["model"] == model}
        ax.plot(names, [values[n] for n in names], color=color,
                marker=marker, linewidth=2, markersize=7, label=label)


def draw_envelopes(ax, comparisons, names):
    for source, color, marker in (("INPOP10a", "#777777", "^"),
                                  ("EPM2011", "#a26b31", "v")):
        values = {r["planet"]: r["magnitude_envelope_mas_cy"]
                  for r in comparisons if r["source"] == source}
        ax.plot(names, [values[n] for n in names], linestyle="--", color=color,
                marker=marker, label=f"{source}: |center| + half-width")


def configure(ax):
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 2e4)
    ax.set_yticks(10.0 ** np.arange(-6, 5, 2))
    ax.set_ylabel("Magnitude of additional perihelion precession [mas/century]")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Solar-system check of the SPARC-calibrated laws", loc="left", pad=16)


def save_figure(results, directory):
    names = [p["name"] for p in results["orbits"]["planets"]]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    draw_predictions(ax, results["predictions"], names)
    draw_envelopes(ax, results["comparisons"], names)
    configure(ax)
    fig.text(0.1, 0.04, "Both predicted shifts are retrograde. Historical sensitivity comparison only.\n"
             "The grey/brown envelopes are not confidence limits; no ephemeris refit or external-field calculation.",
             fontsize=9, color="#444444")
    fig.subplots_adjust(bottom=0.17, left=0.1, right=0.97, top=0.9)
    fig.savefig(directory / "precession_comparison.png", dpi=180)
    fig.savefig(directory / "precession_comparison.pdf")
    plt.close(fig)
