"""Generate all paper figures into paper/figures (PDF + PNG)."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sparc import build_rar, stacked
from forms import dt_form, fit_logA, mcgaugh_form, t_form
from run_btfr import sample_forecast
from run_clusters import component_profile, tg_min_mass

FIGS = Path(__file__).resolve().parent.parent / "paper" / "figures"


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def rar_scales(gb, go):
    models = {"dt": dt_form, "t": t_form, "mcgaugh": mcgaugh_form}
    return {name: 10 ** fit_logA(gb, go, model)[0]
            for name, model in models.items()}


def plot_rar_curves(ax, gb, go, x, scales):
    ax.axvspan(1e-15, 1e-12, color="0.92", label="weak-lensing regime")
    ax.loglog(gb, go, ".", ms=2, alpha=0.25, color="tab:gray")
    ax.loglog(x, dt_form(x, scales["dt"]), "-", c="tab:blue",
              label=r"$\Delta T$ accounting (working form)")
    ax.loglog(x, t_form(x, scales["t"]), "-.", c="tab:purple",
              label=r"full-$T$ accounting")
    ax.loglog(x, mcgaugh_form(x, scales["mcgaugh"]), "--", c="tab:red",
              label="M16 empirical")
    ax.loglog(x, x, ":", c="k", lw=1, label="1:1")
    ax.set_ylabel(r"$g_{\rm obs}$ [m s$^{-2}$]")
    ax.legend(fontsize=8, loc="upper left")


def plot_rar_residuals(ax, gb, go, scale):
    resid = np.log10(go) - np.log10(dt_form(gb, scale))
    ax.semilogx(gb, resid, ".", ms=2, alpha=0.25, color="tab:gray")
    ax.axhline(0, c="tab:blue", lw=1)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xlabel(r"$g_{\rm bar}$ [m s$^{-2}$]")
    ax.set_ylabel("resid [dex]")


def fig1_rar():
    gb, go = stacked(build_rar())
    scales = rar_scales(gb, go)
    x = np.logspace(-15, -8, 300)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.2, 6), sharex=True,
                                  height_ratios=[3, 1])
    plot_rar_curves(ax, gb, go, x, scales)
    plot_rar_residuals(ax2, gb, go, scales["dt"])
    save(fig, "fig1_rar")


def fig2_a0z():
    z = np.linspace(0, 1.6, 200)
    Hz = np.sqrt(0.3 * (1 + z) ** 3 + 0.7)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    ax.plot(z, 1.166 * Hz, "-", c="tab:blue", label=r"M16 $a_0(0)H(z)/H_0$")
    ax.plot(z, 1.4866 * Hz, "-.", c="tab:red", label=r"deep dT proxy $2A H(z)/H_0$")
    ax.plot(z, 1.0 + 1.59 * z, "--", c="tab:orange",
            label="MUSE-DARK III linear fit")
    ax.axhline(1.166, ls=":", c="tab:green", label=r"constant M16 $a_0$")
    ax.errorbar([0], [1.166], yerr=[0.26], fmt="*", ms=12, c="k", label="SPARC fit")
    ax.errorbar([1.0], [2.38], yerr=[[0.10], [0.12]], fmt="o", c="tab:purple",
                label=r"MUSE-DARK III $z\sim1$")
    ax.plot([0.45, 1.25], [1.99, 2.71], "s", c="tab:purple", mfc="none",
            label="bin extremes (approx. z)")
    ax.set_xlabel("z")
    ax.set_ylabel(r"$a_0$ [$10^{-10}$ m s$^{-2}$]")
    ax.legend(fontsize=7.5)
    save(fig, "fig2_a0z")


def fig3_btfr():
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    rows = sample_forecast()
    pts = ax.scatter(rows[:, 1], rows[:, 3], c=rows[:, 0], s=18, cmap="viridis")
    med = np.median(rows[:, 3])
    ax.axhline(med, ls="--", c="tab:red", label=f"median={med:.3f} dex")
    ax.axhspan(-0.06, 0.06, color="0.9", label=r"reported $0.00\pm0.06$ dex")
    ax.set_xlabel(r"$\log_{10}(M_b/M_\odot)$")
    ax.set_ylabel(r"predicted apparent bTFR $\Delta$ZP [dex]")
    fig.colorbar(pts, ax=ax, label="redshift")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig3_btfr")


def fig4_clusters():
    x, Mm, rho = component_profile()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4))
    ax.plot(x, rho, "-", c="tab:blue")
    ax.axhline(0, ls=":", c="k", lw=1)
    ax.set_yscale("symlog", linthresh=1e-26)
    ax.set_xlabel(r"$r/r_{500}$")
    ax.set_ylabel(r"$\rho_{\rm miss}$ [kg m$^{-3}$]")
    ax.set_xlim(0, 1)
    m = rho > 0
    ax2.plot(x[m], [tg_min_mass(r) for r in rho[m]], "-", c="tab:red")
    ax2.set_xlabel(r"$r/r_{500}$")
    ax2.set_ylabel(r"Tremaine--Gunn $m_{\min}$ [eV]")
    ax2.set_xlim(0, 0.6)
    save(fig, "fig4_clusters")


def main():
    fig1_rar()
    fig2_a0z()
    fig3_btfr()
    fig4_clusters()
    print("figures ->", FIGS)


if __name__ == "__main__":
    main()
