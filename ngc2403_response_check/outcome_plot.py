"""Show the invalid measured-strength extrapolation beside honest weak controls."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ngc2403_response_check.config import OUTPUT


def density_panel(axis):
    data = np.genfromtxt(OUTPUT/"analytic_coupling_l768.csv", names=True, delimiter=",")
    radius, amplitude = data["radius_physical_kpc"], np.hypot(data["S_real"], data["S_imag"])
    axis.plot(radius, amplitude, color="#bd3c36", label="Formal strength 0.05: inadmissible")
    axis.plot(radius, .1*amplitude, color="#2879ad", label="Verified artificial strength 0.005")
    axis.axhline(1., ls=":", color="#bd3c36", label="Above 1: negative density at some angles")
    axis.axvspan(2, 4.5, color="#a5bec9", alpha=.23)
    axis.set(xlabel="Physical radius [kpc]", ylabel="Gas density perturbation |S|", xlim=(.5, 12), ylim=(0, 1.6))
    axis.set_title("Resolved conditional linear response", fontweight="bold")
    axis.legend(fontsize=8, loc="upper right")


def metric_panel(axis, records, choice):
    labels = ["Axisymmetric\nstrength 0", "Gas gravity frozen\nstrength 0.05", "Resolved coupled\nstrength 0.005"]
    values = [row["matched_gaussian_velocity_rms_kms"] if choice == "velocity" else 100*row["brightness"]["relative_spatial_brightness_rms"] for row in records]
    axis.bar(np.arange(3), values, color=["#8c99a2", "#509db4", "#2879ad"], width=.58)
    axis.set_xticks(np.arange(3), labels, fontsize=9)
    axis.set_ylim(0, 9 if choice == "velocity" else 45)
    axis.set_ylabel("RMS [km/s]" if choice == "velocity" else "Relative brightness RMS [%]")
    axis.set_title("Matched velocity residual" if choice == "velocity" else "Predicted vs observed HI brightness", fontweight="bold")
    for index, value in enumerate(values):
        axis.text(index, value*1.025, f"{value:.2f}", ha="center")


def main():
    names = ("axisymmetric_control", "weak_cowling_control", "resolved_weak_control")
    records = [json.loads((OUTPUT/(name+".json")).read_text(encoding="utf-8"))["comparison"] for name in names]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    density_panel(axes[0])
    metric_panel(axes[1], records, "velocity")
    metric_panel(axes[2], records, "brightness")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)
    figure.suptitle("NGC2403: conditional source-to-gravity-to-gas calculation", fontsize=16)
    figure.text(.5, .018, "Left: even 5% of measured stellar m2 gives an inadmissible linear response in the chosen static finite-annulus model.\nRight: 783 spectra with physical brightness; different artificial source controls, not galaxy fits. Neither nonlinear equilibrium nor a gravity verdict is established.", ha="center", fontsize=10)
    figure.tight_layout(rect=(0, .12, 1, .94))
    figure.savefig(OUTPUT/"stage_diagnostics.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()
