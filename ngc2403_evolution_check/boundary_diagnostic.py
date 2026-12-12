"""Attribute saved continuity defects without changing evolution or boundaries."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

from ngc2403_evolution_check.config import KMS_KPC_TO_MYR, OUTPUT
from ngc2403_evolution_check.dynamics import (SCHEME, derivative_matrix, evolution_operator,
                                             right_hand_side, unpack_state, validate_operator)
from ngc2403_evolution_check.quadrature_summary import validate_evolution_record
from ngc2403_evolution_check.source_sampling import resampled_source
from ngc2403_gravity_response import load_source
from ngc2403_response_check.background import background_values, make_background


def read_arrays(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def load_context(prefix):
    path = OUTPUT/prefix
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    saved = read_arrays(path.with_suffix(".npz"))
    validate_evolution_record(prefix, saved, metadata, SCHEME)
    kernel = read_arrays(OUTPUT/(metadata["kernel"]+".npz"))
    source, _ = resampled_source(load_source(), metadata["settings"]["source_spacing_kpc"])
    field = {"radius_kpc": kernel["radius"], "g0_kms2_kpc": kernel["force0"], "phi2_kms2": np.zeros(len(kernel["radius"]))}
    work = evolution_operator(kernel, metadata["settings"], metadata["pattern_kms_kpc"])
    validate_operator(metadata, work)
    return {"prefix": prefix, "saved": saved, "kernel": kernel, "work": work, "metadata": metadata,
            "background": make_background(source, field, metadata["settings"]),
            "run_sha256": hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest()}


def snapshot(context, time):
    saved, work = context["saved"], context["work"]
    indices = np.flatnonzero(np.isclose(saved["time_myr"], time, rtol=0., atol=1e-10))
    if len(indices) != 1:
        raise ValueError("Snapshot must exist at the requested time")
    state = saved["states"][indices[0]]
    values = unpack_state(state, len(work["radius"]))
    rates = unpack_state(right_hand_side(time, state, work)/KMS_KPC_TO_MYR, len(work["radius"]))
    return {"values": values, "rates": rates, "time_myr": time}


def samples(context, current, radius, boundary_type):
    nodes = context["work"]["radius"]
    splines = {key: CubicSpline(nodes, value, bc_type=boundary_type) for key, value in current["values"].items()}
    rates = CubicSpline(nodes, current["rates"]["S"], bc_type=boundary_type)(radius)
    values = {key: spline(radius) for key, spline in splines.items()}
    derivative = splines["U"](radius, 1)
    bg = background_values(radius, context["background"])
    work, mode = context["work"], context["work"]["settings"]["mode"]
    defect = rates+1j*mode*(bg["omega"]-work["pattern"])*values["S"]
    defect += derivative+(1/radius+bg["log_gradient"])*values["U"]+1j*mode*values["V"]/radius
    return defect, bg


def continuum_report(context, current, boundary_type):
    nodes = context["work"]["radius"]
    radius = np.linspace(nodes[0], nodes[-1], 8*(len(nodes)-1)+1)
    defect, bg = samples(context, current, radius, boundary_type)
    normalized, step = abs(defect)/bg["omega"], nodes[1]-nodes[0]
    regions = {"closed_interval_and_one_sided_limits": np.ones(len(radius), bool),
               "exclude_one_cell": (radius >= nodes[0]+step) & (radius <= nodes[-1]-step),
               "exclude_two_cells": (radius >= nodes[0]+2*step) & (radius <= nodes[-1]-2*step),
               "selected_2_to_4p5": (radius >= 2.) & (radius <= 4.5)}
    peaks = {name: {"max_complex_continuity_over_omega": float(np.max(normalized[mask])),
                    "peak_radius_kpc": float(radius[mask][np.argmax(normalized[mask])])} for name, mask in regions.items()}
    return {"reconstruction": boundary_type, "regions": peaks,
            "boundary_limits_over_omega": normalized[[0, -1]].tolist(),
            "scope": "Exact phase-amplitude bound of the linear continuity residual. Excluding cells diagnoses localization; it is not a relaxed validation gate."}


def complex_pairs(values):
    return [[float(value.real), float(value.imag)] for value in np.asarray(values)]


def endpoint_attribution(context, current):
    work, p = context["work"], current["values"]
    radius, gamma, omega = work["radius"], work["background"]["mass_weight"], work["background"]["omega"]
    mode = work["settings"]["mode"]
    divergence = (work["derivative"]@(gamma*p["U"]))/gamma
    omitted = divergence+1j*mode*p["V"]/radius
    nodal = current["rates"]["S"]+1j*mode*(omega-work["pattern"])*p["S"]+omitted
    natural, bg = samples(context, current, radius, "natural")
    du = CubicSpline(radius, p["U"], bc_type="natural")(radius, 1)
    reconstruction = du+(1/radius+bg["log_gradient"])*p["U"]-divergence
    edge = np.array([0, len(radius)-1])
    return {"omitted_continuity_rhs_over_omega_real_imag": complex_pairs(omitted[edge]/omega[edge]),
            "natural_gradient_correction_over_omega_real_imag": complex_pairs(reconstruction[edge]/omega[edge]),
            "natural_continuity_limit_over_omega_real_imag": complex_pairs(natural[edge]/omega[edge]),
            "decomposition_max_absolute_error": float(np.max(abs(natural[edge]-omitted[edge]-reconstruction[edge])/omega[edge])),
            "SBP_interior_closure_over_omega": float(np.max(abs(nodal[1:-1])/omega[1:-1])),
            "endpoint_S_and_Sdot_are_zero": bool(np.all(p["S"][edge] == 0) and np.all(current["rates"]["S"][edge] == 0)),
            "identity": "Cnatural(edge)=B(edge)+[Uprime_natural+(1/R+lnSigma0prime)U-D(Gamma U)/Gamma]; B=D(Gamma U)/Gamma+imV/R. Smooth compatibility would require C(edge)=0."}


def flux_balance(context, current):
    work, p = context["work"], current["values"]
    radius, gamma, omega = work["radius"], work["background"]["mass_weight"], work["background"]["omega"]
    mode, weight = work["settings"]["mode"], work["norm_weights"]
    temporal = current["rates"]["S"]+1j*mode*(omega-work["pattern"])*p["S"]+1j*mode*p["V"]/radius
    flux = gamma*p["U"]
    integrated = np.sum(weight[1:-1]*gamma[1:-1]*temporal[1:-1])
    derivative = work["derivative"]@flux
    effective = flux[0]-flux[-1]+weight[0]*derivative[0]+weight[-1]*derivative[-1]
    pointwise = flux[0]-flux[-1]
    return {"interior_harmonic_balance_absolute_error": float(abs(integrated-effective)),
            "effective_minus_point_edge_flux_absolute": float(abs(effective-pointwise)),
            "identity": "sum_interior H Gamma temporal = F0-FN+H0(DF)0+HN(DF)N, F=Gamma U.",
            "scope": "Complex m2 radial harmonic moment, not the azimuth-integrated mass. Endpoint continuity is projected out, so its H-weighted derivative terms correct the pointwise boundary flux."}


def polynomial_reconstruction():
    records = []
    for count in (65, 129, 257):
        radius = np.linspace(0., 1., count)
        error = derivative_matrix(radius)@radius**2-2*radius
        natural = CubicSpline(radius, radius**2, bc_type="natural")(radius, 1)-2*radius
        polynomial = CubicSpline(radius, radius**2)(radius, 1)-2*radius
        records.append({"nodes": count, "SBP_endpoint_error_x2": float(np.max(abs(error[[0, -1]]))),
                        "SBP_interior_error_x2": float(np.max(abs(error[1:-1]))),
                        "natural_cubic_endpoint_error_x2": float(np.max(abs(natural[[0, -1]]))),
                        "not_a_knot_cubic_endpoint_error_x2": float(np.max(abs(polynomial[[0, -1]])))})
    return {"records": records, "scope": "Input x^2 is exact and has nonzero endpoint curvature. SBP(4,2) differentiates it exactly; natural-cubic curvature constraints still create O(h) endpoint derivative error. Reconstruction is not chosen by minimizing its residual."}


def diagnose_run(prefix):
    context = load_context(prefix)
    records = []
    for time in (28., 300.):
        current = snapshot(context, time)
        records.append({"time_myr": time, "endpoint_attribution": endpoint_attribution(context, current),
                        "reconstructions": [continuum_report(context, current, kind) for kind in ("natural", "not-a-knot")],
                        "harmonic_flux_balance": flux_balance(context, current)})
    return {"run_prefix": prefix, "run_sha256": context["run_sha256"], "kernel": context["metadata"]["kernel"],
            "fluid_scheme": SCHEME, "fluid_operator_sha256": context["metadata"]["fluid_operator_sha256"],
            "source_sha256": context["metadata"]["source_sha256"], "snapshots": records,
            "background_reconstruction": "Same stored kernel monopole values and original source log-density spline. Dense Omega uses cubic interpolation of stored force0; endpoint values match the runtime equilibrium."}


def method_scope():
    return {"method": "One diagonal-norm SBP(4,2) derivative, same Sedge=0 energy-orthogonal projection, paired pressure gradient and Gamma-weighted conservative divergence; no added damping or fitted parameters.",
            "energy_identity": "For acoustic U,S, E=U*H Gamma U+cs^2 S*H Gamma S. HD+D*H=B gives dE/dt=-2cs^2 Re[Gamma conj(U) S]_edges=0 under Sedge=0. Rotation/shear and the nonlocal gravity operator require their own energy bounds; this is not a positive full-galaxy energy theorem.",
            "boundary_compatibility": "Sedge=0 is one pressure/reflection condition per edge. Continuity compatibility is a smooth-solution requirement, not permission to impose an independent Uedge=0 condition as well.",
            "reconstruction": "Natural cubic remains the primary continuous representation and density source basis. Its zero endpoint curvature is not physical boundary data and can retain O(h) trace error despite the higher-order SBP derivative. Alternative cubic reconstruction is a diagnostic only.",
            "acceptance": "After gravity-grid convergence: verify SBP/pressure-energy identity, generic nonzero-curvature boundary controls, radial refinement at fixed physical boundary, and RK4 step refinement under the updated spectral/CFL bound. Do not fix the force by replacing only Dphi with an unrelated stencil.",
            "references": ["https://www.ams.org/journals/mcom/1995-64-211/S0025-5718-1995-1297474-X/", "https://arxiv.org/abs/1311.4984"]}


def run(prefix=None):
    names = [prefix] if prefix else [f"evolution_n{nodes}_outer12p0_quadrature_{pattern}_sbp42" for nodes in (129, 257)
                                     for pattern in ("static", "tw_sensitivity", "offset_sensitivity")]
    report = {"cases": [diagnose_run(name) for name in names], "polynomial_control": polynomial_reconstruction(),
              "method": method_scope(), "physical_boundary_changed": False,
              "scope": "Read-only attribution on saved states. Continuity contains no gravitational-force term directly; gravity changes the trajectories, so rerun this diagnostic after updating the operator. No physical criterion is weakened.",
              "context7": "Unavailable; existing APIs and primary SBP literature used."}
    name = "boundary_continuity_"+prefix+".json" if prefix else "boundary_sbp42_diagnostic.json"
    (OUTPUT/name).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(OUTPUT/name)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
