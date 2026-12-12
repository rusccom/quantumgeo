"""Reproduce local WKB diagnostics without claiming global stability."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ngc2403_gravity_response import load_source
from ngc2403_mode_check.local_stability import (cartesian_jet, dispersion, equilibrium, gravity_kernel,
                                               limit_controls, newtonian_background, radial_ordering)

OUTPUT = Path(__file__).parent/"results"
INPUT = Path(__file__).resolve().parents[1]/"ngc2403_response_check/results/analytic_coupling_l768_candidate.npz"
GRID = {"radial_count": 1801, "max_degree": 192, "angular_count": 384}
FINE = {"radial_count": 3001, "max_degree": 320, "angular_count": 512}
ASSUMPTIONS = {
    "status": "frozen_coefficient_local_WKB_diagnostic_not_global_stability",
    "perturbation": "Axisymmetric radial plane wave exp[i(k_R x-omega t)]; fixed sech^2(z/h)/(2h) profile, h=source gas height; only atomic HI+He responds. Stars and H2 are rigid background.",
    "dynamics": "Same existing planar isothermal gas closure, c_s=10 km/s, height-independent velocity and midplane force. kappa includes the same background pressure gradient. No vertical hydrostatic or vertical-mode solution.",
    "action": "Same nu2, Q(0)=0, f=U/(U+ell^2 W), a0 and ell=0.1pc. Newtonian g and H include both finite-height source components; no imposed external field, matching this galaxy solver.",
    "symbol": "D=g.g+ell^2 H:H; f=g.g/D; C=nu-Q(s^2)/s^2; N=dnu/dln(s); alpha=nu-(1-f)C; beta=f C. M(K)=alpha+ell^2 beta K^2+[f N+4(1-f)C](g.K)^2/(D K^2)+ell^4 f(N-4C)(H:KK)^2/(D K^2). Mixed imaginary terms cancel.",
    "kernel": "Fhat(q)=pi*h*q/[2*sinh(pi*h*q/2)]. B(k)=2*k*integral_{-infinity}^{infinity} Fhat(q) M(k,q)/(k^2+q^2) dq/(2*pi). A single Fhat uses the midplane force, not the vertically averaged force (which would use Fhat^2 for constant coefficients).",
    "dispersion": "omega^2=kappa^2+c_s^2*k^2-2*pi*G*Sigma_HIHe*abs(k)*B(k). Positive values apply only to this gas-only frozen-coefficient local model, not global m=2 stability or transient amplification.",
    "freezing": "All action coefficients, g and H are held constant at each midplane point. Gradients of these coefficients in the linearized action operator are omitted. The finite-height source kernel is exact only for that frozen operator.",
    "guards": "Report epsilon_R=max(1/R,|dlnSigma/dR|,|dlnkappa/dR|,|dlng_R/dR|)/k. Chosen screening guard epsilon_R<=0.1; vertical kernel change with coefficients frozen at z=h <=10%. These are heuristic ordering diagnostics, not error bounds or proof of WKB validity.",
    "vertical_sensitivity": "Recompute the even-q kernel after freezing the actual background at z=h and 2h. These are sensitivity comparisons, not a vertically variable-coefficient solution; z=h contains only tanh(1)=76.2% of the gas column.",
    "resolution": "R=0.5..12kpc; lambda=0.1..8kpc sampled analytically in the local kernel. Compare vertical quadrature128/256 and background1801/l192/theta384 versus3001/l320/theta512. Eight samples per wavelength of the existing source/gravity grid is reported only as global-grid comparability, not as a restriction on the analytic Fourier kernel.",
    "Q_N": "Q_N=c_s*kappa/(pi*G*Sigma_HIHe) is a Newtonian razor-thin gas reference with the same actual rotation; Q_N>1 does not establish GQUMOND stability.",
    "limitations": "No collisionless stellar response, multi-component modes, nonaxisymmetric modes, finite-annulus boundary eigenmodes, pattern speed or corotation calculation; no eigenvalue stability or nonlinear evolution claim.",
    "sources": ["https://arxiv.org/html/1808.10545", "https://arxiv.org/abs/2305.01589",
                "https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.roots_legendre.html"],
    "context7": "Unavailable in current tool catalog; official primary documentation consulted."}


def write_json(name, data):
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT/name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def input_field(path=INPUT):
    stored = np.load(path)
    return {key: stored["linear_"+key] for key in ("radius_kpc", "g0_kms2_kpc", "phi2_kms2")}


def prepare(source, radius, wavelength):
    model = newtonian_background(source, GRID)
    jet = cartesian_jet(model, radius, 0.)
    values = equilibrium(source, input_field(), radius, 10.)
    kernel = gravity_kernel(jet, wavelength, model["options"], source["gas_height_kpc"], 256)
    return {"model": model, "jet": jet, "values": values, "kernel": kernel,
            "omega2": dispersion(values, wavelength, kernel, 10.)}


def sensitivity(source, radius, wavelength, primary):
    height, options = source["gas_height_kpc"], primary["model"]["options"]
    kernels = {"quadrature128": gravity_kernel(primary["jet"], wavelength, options, height, 128)}
    for factor in (1, 2):
        jet = cartesian_jet(primary["model"], radius, factor*height)
        kernels["z"+str(factor)+"h"] = gravity_kernel(jet, wavelength, options, height, 256)
    fine = newtonian_background(source, FINE)
    kernels["background_fine"] = gravity_kernel(cartesian_jet(fine, radius, 0.), wavelength, fine["options"], height, 256)
    kernels["ell0"] = gravity_kernel(primary["jet"], wavelength, options | {"ell_kpc": 0.}, height, 256)
    return kernels


def scan_summary(radius, wavelength, values, mask):
    selected = np.where(mask, values, np.inf)
    row, column = np.unravel_index(np.argmin(selected), selected.shape)
    valid = bool(np.any(mask))
    negative = mask & (values < 0)
    growth = np.sqrt(np.maximum(-values[negative], 0))
    return {"sample_count": int(mask.sum()), "negative_count": int(negative.sum()),
            "minimum_omega2_kms2_kpc2": float(selected[row, column]) if valid else None,
            "minimum_at_radius_kpc": float(radius[row]) if valid else None,
            "minimum_at_wavelength_kpc": float(wavelength[column]) if valid else None,
            "shortest_growth_time_myr": float(977.79222168/np.max(growth)) if len(growth) else None,
            "growth_time_scope": "1/sqrt(-omega^2) of the frozen operator only; no global growth rate."}


def diagnostics(source, radius, wavelength, primary, kernels):
    base, values = primary["kernel"], primary["values"]
    epsilon = radial_ordering(radius, values, primary["jet"], wavelength)
    vertical = abs(kernels["z1h"]-base)/abs(base)
    guards = (epsilon <= .1) & (vertical <= .1)
    changes = {key: float(np.max(abs(value-base)/abs(base))) for key, value in kernels.items()}
    frequency = {key: float(np.max(abs(dispersion(values, wavelength, value, 10.)-primary["omega2"])/values["kappa2"][:, None])) for key, value in kernels.items()}
    selected = np.broadcast_to(((radius >= 2) & (radius <= 4.5))[:, None], base.shape)
    scans = {"whole_formal": scan_summary(radius, wavelength, primary["omega2"], np.ones_like(guards)),
             "selected_formal": scan_summary(radius, wavelength, primary["omega2"], selected),
             "whole_guarded": scan_summary(radius, wavelength, primary["omega2"], guards),
             "selected_guarded": scan_summary(radius, wavelength, primary["omega2"], guards & selected)}
    return {"relative_kernel_changes": changes, "max_omega2_change_over_kappa2": frequency, "scans": scans}, epsilon, vertical, guards


def refinement(source, radius, primary):
    wavelength = np.geomspace(.1, 8, 361)
    kernel = gravity_kernel(primary["jet"], wavelength, primary["model"]["options"], source["gas_height_kpc"], 256)
    fine = dispersion(primary["values"], wavelength, kernel, 10.)
    change = abs(np.min(fine, axis=1)-np.min(primary["omega2"], axis=1))/primary["values"]["kappa2"]
    path = INPUT.with_name("analytic_coupling_r3001_candidate.npz")
    values = equilibrium(source, input_field(path), radius, 10.)
    return {"wavelength181_to361_max_change_in_min_omega2_over_kappa2": float(np.max(change)),
            "wavelength361_minimum_omega2_kms2_kpc2": float(np.min(fine)),
            "equilibrium1801_l768_to3001_l512_max_relative_kappa2_change": float(np.max(abs(values["kappa2"]/primary["values"]["kappa2"]-1))),
            "fine_equilibrium_npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "scope": "Each term is refined separately; positivity remains a frozen-operator diagnostic."}


def numerical_checks(report, controls, refined):
    residuals = [value for key, value in controls.items() if key.endswith("error")]
    checks = {"analytic_and_newtonian_controls": max(residuals) < 1e-6,
              "quadrature_kernel": report["relative_kernel_changes"]["quadrature128"] < 1e-8,
              "newtonian_background_kernel": report["relative_kernel_changes"]["background_fine"] < 1e-3,
              "wavelength_minimum": refined["wavelength181_to361_max_change_in_min_omega2_over_kappa2"] < 1e-3,
              "equilibrium_kappa2": refined["equilibrium1801_l768_to3001_l512_max_relative_kappa2_change"] < 1e-3}
    return {"checks": checks, "all_pass": all(checks.values()), "scope": "Numerical evaluation of the frozen local model only; not physical or global stability."}


def physical_record(source, radius, wavelength, primary, guards):
    ratio = primary["omega2"]/primary["values"]["kappa2"][:, None]
    selected = np.broadcast_to(((radius >= 2) & (radius <= 4.5))[:, None], ratio.shape)
    return {"sound_kms": 10., "gas_height_kpc": source["gas_height_kpc"],
            "radius_count": len(radius), "wavelength_count": len(wavelength), "wavelength_range_kpc": [.1, 8.],
            "minimum_omega2_over_kappa2_formal": float(np.min(ratio)),
            "minimum_omega2_over_kappa2_guarded": float(np.min(ratio[guards])),
            "minimum_omega2_over_kappa2_selected_guarded": float(np.min(ratio[guards & selected])),
            "guarded_wavelength_extent_kpc": wavelength[np.any(guards, axis=0)][[0, -1]].tolist(),
            "guarded_extent_scope": "Extent over all radii; not every radius supports every wavelength in this interval."}


def save_arrays(radius, wavelength, primary, support, source):
    epsilon, vertical, guards = support
    values, omega = primary["values"], primary["omega2"]
    index = np.argmin(omega, axis=1)
    dr = radius*np.expm1(np.log(300/1e-6)/(GRID["radial_count"]-1))
    comparable = wavelength[None, :] >= 8*np.maximum(dr[:, None], np.max(np.diff(source["radius_kpc"])))
    arrays = {"radius_kpc": radius, "wavelength_kpc": wavelength, "kernel": primary["kernel"], "omega2": omega,
              "epsilon_R": epsilon, "relative_vertical_kernel_change_h": vertical, "ordering_guard": guards,
              "eight_samples_global_grid_comparability": comparable}
    np.savez_compressed(OUTPUT/"local_stability_arrays.npz", **arrays)
    table = np.column_stack((radius, values["omega"], values["kappa"], values["Q_N_reference"], values["pressure_force_fraction"],
                             wavelength[index], omega[np.arange(len(radius)), index], epsilon[np.arange(len(radius)), index],
                             vertical[np.arange(len(radius)), index], guards[np.arange(len(radius)), index]))
    header = "radius_kpc,Omega_kms_kpc,kappa_kms_kpc,Q_N_reference,pressure_force_fraction,least_omega2_wavelength_kpc,least_omega2_kms2_kpc2,epsilon_R_at_min,vertical_change_h_at_min,heuristic_guard_at_min"
    np.savetxt(OUTPUT/"local_stability_profiles.csv", table, delimiter=",", header=header, comments="")


def plot_result(radius, wavelength, primary, support):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    values = primary["values"]
    axes[0].plot(radius, values["omega"], label="Omega")
    axes[0].plot(radius, values["kappa"], label="kappa (with pressure)")
    axes[0].set(xlabel="R [kpc]", ylabel="Frequency [km/s/kpc]"); axes[0].legend(fontsize=8)
    axes[1].plot(radius, values["Q_N_reference"], label="Newtonian thin-gas reference")
    axes[1].axhline(1, color="gray", ls=":"); axes[1].set(xlabel="R [kpc]", ylabel="Q_N; not a GQ stability criterion")
    image = axes[2].pcolormesh(radius, wavelength, (primary["omega2"]/values["kappa2"][:, None]).T, shading="auto", cmap="coolwarm", vmin=-1, vmax=3)
    axes[2].contour(radius, wavelength, support[2].T.astype(float), levels=[.5], colors="black", linewidths=.7)
    axes[2].set(xlabel="R [kpc]", ylabel="Wavelength [kpc]", yscale="log", title="Frozen action: omega²/kappa²")
    figure.colorbar(image, ax=axes[2])
    figure.suptitle("Local axisymmetric WKB diagnostic; no global stability conclusion\nBlack contour: heuristic radial/vertical ordering guard")
    figure.savefig(OUTPUT/"local_stability.png", dpi=170)
    plt.close(figure)


def run():
    started = perf_counter()
    write_json("local_stability_assumptions.json", ASSUMPTIONS)
    source, radius, wavelength = load_source(), np.linspace(.5, 12, 231), np.geomspace(.1, 8, 181)
    primary = prepare(source, radius, wavelength)
    kernels = sensitivity(source, radius, wavelength, primary)
    report, epsilon, vertical, guards = diagnostics(source, radius, wavelength, primary, kernels)
    controls = limit_controls(primary["jet"], primary["model"]["options"], wavelength, source["gas_height_kpc"])
    refined = refinement(source, radius, primary)
    report.update({"source_sha256": source["source_sha256"], "background_npz_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                   "action_parameters": primary["model"]["options"], "controls": controls, "refinement": refined, "assumptions": ASSUMPTIONS,
                   "Q_N_range": [float(np.min(primary["values"]["Q_N_reference"])), float(np.max(primary["values"]["Q_N_reference"]))],
                   "global_stability_established": False, "runtime_seconds": perf_counter()-started})
    report["numerical_evaluation"] = numerical_checks(report, controls, refined)
    report["physical_parameters_and_margins"] = physical_record(source, radius, wavelength, primary, guards)
    save_arrays(radius, wavelength, primary, (epsilon, vertical, guards), source)
    write_json("local_stability.json", report)
    plot_result(radius, wavelength, primary, (epsilon, vertical, guards))
    print(json.dumps({"runtime_seconds": report["runtime_seconds"], "controls": controls, "scans": report["scans"]}))


if __name__ == "__main__":
    run()
