"""Structured provenance, covariance arrays and compact visual diagnostics."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_noise_check.config import OUTPUT
from ngc2403_noise_check.diagnostics import all_models
from ngc2403_noise_check.model import simulate_noise


def save_json(name, record):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/name).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_arrays(context, model):
    keys = ("spatial_covariance", "channel_covariance", "spatial_factor", "channel_factor", "normalized_std", "off_line_mask")
    packed = {label+"/"+key: value[key] for label, value in all_models(model).items() for key in keys}
    packed.update({key: model[key] for key in ("sample_indices", "axis_kms", "positions_arcsec", "noise_jy_beam", "baseline_jy_beam", "original_mask50", "normalized_observed_off_line")})
    packed["example_seed240311"] = simulate_noise(context, model, 240311)
    np.savez_compressed(OUTPUT/"noise_models.npz", **packed)


def save_pairs(models):
    rows = [row | {"scenario": name} for name, model in models.items() if "spatial" in model["diagnostics"]
            for row in model["diagnostics"]["spatial"]["pairs"]]
    with (OUTPUT/"spatial_pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_spectral(axis, model):
    records = model["diagnostics"]["spectral"]["lags"]
    axis.plot([row["lag"] for row in records], [row["correlation"] for row in records], "o-", label="Raw off-line estimate")
    axis.plot(np.arange(13), model["channel_covariance"][0, :13], ".-", label="Bounded Toeplitz model")
    axis.axhline(0, color="black", lw=.6)
    axis.set(xlabel="Channel lag", ylabel="Correlation", title="Spectral dependence")
    axis.legend(fontsize=8)


def plot_spatial(axis, model):
    rows = model["diagnostics"]["spatial"]["pairs"]
    radius = [np.mean(row["distance_arcsec"]) for row in rows]
    for key, label in (("correlation", "Raw estimate"), ("model_prediction", "Bounded model"), ("beam_prediction", "Beam autocorrelation")):
        axis.plot(radius, [row[key] for row in rows], "o-", label=label)
    centered = model["alternatives"]["centered_separable"]["diagnostics"]["spatial"]["pairs"]
    axis.plot(radius, [row["correlation"] for row in centered], "o-", label="After channel-mean removal")
    axis.set(xlabel="Pair separation [arcsec]", ylabel="Correlation", xscale="log", title="Spatial pairs; no independent-pair error bars")
    axis.legend(fontsize=8)


def plot_support(axis, model):
    axis.plot(model["axis_kms"], model["off_line_mask"].sum(axis=0))
    axis.set(xlabel="Channel velocity [km/s]", ylabel="Available off-line positions", title="Mask |v - reference| > 80 km/s")
    axis.axhline(len(model["sample_indices"]), color="black", lw=.6, ls="--")


def figure(model):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    plot_spectral(axes[0], model)
    plot_spatial(axes[1], model)
    plot_support(axes[2], model)
    fig.suptitle("NGC2403: conditional noise calibration on 783 positions; no unique likelihood")
    fig.savefig(OUTPUT/"noise_diagnostics.png", dpi=170)
    plt.close(fig)
