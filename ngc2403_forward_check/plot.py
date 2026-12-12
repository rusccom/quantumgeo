"""Plot measured and identically reduced synthetic circular coefficients."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw_models(axes, result):
    styles = [("nominal", "Fixed GQUMOND", "#ad3935"),
              ("dense_stellar_shape", "Dense stellar profile", "#b87924"),
              ("empirical_control", "Empirical circular control", "#236c8c")]
    for key, label, color in styles:
        rows = result["scenarios"][key]["rings"]
        radius = [row["radius_kpc"] for row in rows]
        axes[0].plot(radius, [row["model_c1_kms"] for row in rows], "o-", color=color, label=label)
        axes[1].plot(radius, [row["model_minus_observed_kms"] for row in rows], "o-", color=color)
    rows = result["scenarios"]["nominal"]["rings"]
    axes[0].plot([row["radius_kpc"] for row in rows], [row["c1_kms"] for row in rows],
                 "ks--", label="Observed Gaussian velocities")


def make_plot(result, path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    draw_models(axes, result)
    axes[0].set_ylabel("Nominal ring c1 [km/s]")
    axes[0].set_title("NGC2403: matched spectral forward experiment")
    axes[0].legend(fontsize=9)
    axes[1].axhline(0, color="0.4", linewidth=1)
    axes[1].set_ylabel("Model minus observed [km/s]")
    axes[1].set_xlabel("Nominal radius at 3.16 Mpc [kpc]")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)
