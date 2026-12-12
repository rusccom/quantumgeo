"""Compact numeric artifacts and an explicit identifiability figure."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ngc2403_recovery_check.config import OUTPUT, SETTINGS


def save_json(name, value):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    default = lambda item: item.tolist() if isinstance(item, np.ndarray) else item.item()
    (OUTPUT / name).write_text(json.dumps(value, indent=2, default=default, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(result):
    return {"sample_count": result["sample_count"], "family": result["family"], "ensemble": result["ensemble"],
            "paired_noise_sensitivity": result["paired_noise_sensitivity"],
            "rank": result["rank"], "geometry_requirements": result["geometry_requirements"],
            "quadrature": result["quadrature"], "decision": result["decision"],
            "scope_limit": result["scope"]["decision_limit"]}


def make_plot(result):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    rows = result["inclination_profile"]
    angle = [row["inclination_deg"] for row in rows]
    axes[0].plot(angle, [row["monopole_speed_3kpc_kms"] for row in rows])
    axes[0].set(xlabel="Inclination [deg]", ylabel="Vmono at 3 kpc [km/s]", title="Different admissible potentials")
    axes[1].plot(angle, [row["profile_rss_minus_minimum"] for row in rows])
    axes[1].set(xlabel="Inclination [deg]", ylabel="Change in whitened RSS", ylim=(-1., 1.), title="Identical synthetic observations")
    axes[1].text(.05, .9, f"Roundoff variation {max(abs(row['profile_rss_minus_minimum']) for row in rows):.1e}", transform=axes[1].transAxes, fontsize=9)
    recovered = [row["recovered_monopole_speed_kms"] for row in result["recovery"] if row["weighting"] == "correlated"]
    axes[2].hist(recovered, bins=8)
    axes[2].axvline(SETTINGS["reference_monopole_speed_kms"], color="black", linestyle="--")
    axes[2].set(xlabel="Recovered Vmono [km/s]", ylabel="Noise realizations", title="Known-geometry positive control")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle("Exact isothermal tracer control; not a fitted model of NGC2403 or a gravity-law exclusion", fontsize=11)
    fig.savefig(OUTPUT / "identifiability.png", dpi=170)
    plt.close(fig)
