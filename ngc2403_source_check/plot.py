"""Standalone scientific source/foreground/phase diagnostic."""
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_source_check.geometry import OUTPUT, context, load_map
from ngc2403_source_check.photometry import main_measurement
from ngc2403_source_check.validation import read_table


def plot_map(axis, sky, primary):
    shown = np.arcsinh(np.maximum(primary["image"], 0) / .05)
    axis.imshow(shown, origin="lower", cmap="gray", vmin=0, vmax=3)
    mask = np.where(primary["foreground"], 1., np.nan)
    axis.imshow(mask, origin="lower", cmap="autumn", alpha=.3, vmin=0, vmax=1)
    contours = axis.contour(primary["coordinates"]["radius"], levels=[2,4,8], colors="cyan", linewidths=.6)
    axis.clabel(contours, fontsize=8, fmt="%g kpc")
    axis.set_title("SINGS 3.6 micron; Gaia foreground masks")
    axis.set_xlabel("Analysis pixel (west)")
    axis.set_ylabel("Analysis pixel (north)")


def plot_profiles(axes):
    for label, filename in (("primary", "source_profiles.csv"), ("inclination63", "source_profiles_inclination63.csv"),
                            ("larger mask", "source_profiles_larger_foreground_mask.csv"), ("dust veto", "source_profiles_dust_bright_veto.csv")):
        table = read_table(filename)
        ratio = (table["star_surface2_real_msun_pc2"]+1j*table["star_surface2_imag_msun_pc2"])/table["star_surface0_msun_pc2"]
        radius = table["radius_kpc"]
        keep = (radius >= .5) & (radius <= 8.4)
        axes[0].plot(radius[keep], abs(ratio[keep]), label=label)
        axes[1].plot(radius[keep], (-np.angle(ratio[keep])*90/np.pi)%180, label=label)
    axes[0].set_ylabel("Chosen |Sigma2| / Sigma0")
    axes[1].set_ylabel("Overdensity phase NE (degrees)")
    axes[1].set_xlabel("Physical radius (kpc)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylim(0,180)


def run():
    sky = load_map(context(), stride=3)
    primary = main_measurement(sky, context())
    figure = plt.figure(figsize=(12,7))
    grid = figure.add_gridspec(2,2, width_ratios=[1.1,1])
    plot_map(figure.add_subplot(grid[:,0]), sky, primary)
    plot_profiles([figure.add_subplot(grid[0,1]), figure.add_subplot(grid[1,1])])
    figure.suptitle("Independent imaging shape; SPARC radial mass normalization. Sensitivities are not error bars.", fontsize=11)
    figure.tight_layout()
    figure.savefig(OUTPUT / "source_diagnostics.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    run()
