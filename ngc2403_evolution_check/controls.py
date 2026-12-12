"""Analytic physical diagnostics of the production SBP(4,2) evolution."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import expm

from ngc2403_evolution_check.config import BASE, KMS_KPC_TO_MYR, OUTPUT
from ngc2403_evolution_check.analytic_wave import (DURATION, EPSILON, OMEGA, SOUND,
                                             component_error, control_kernel, exact_state)
from ngc2403_evolution_check.dynamics import SCHEME, evolution_operator, operator_digest, rk4_step, unpack_state
from ngc2403_evolution_check.radial_derivative import REFERENCE, derivative_matrix, norm_weights

SAMPLE_MYR = 2.
SCOPE = {
    "purpose": "Production SBP(4,2) evolution operator used directly; no galaxy or self-gravity stability claim.",
    "operator": "Fourth-order centered interior, second-order first/last four rows, positive diagonal H. HD+D^T H=diag(-1,0,...,0,1).",
    "boundary": "Only S=0 at both endpoints. These degrees of freedom remain eliminated from the state, equivalent to an H-orthogonal homogeneous boundary projection. U,V remain free; no damping or extra wall condition.",
    "equations": "m=0, no perturbation gravity, Gamma=R Sigma0=1, Omega=30, kappa^2=4 Omega^2, cs=10. U_t=2Omega V-cs^2 D S; V_t=-2Omega U; S_t=-D U in the interior, with km/s/kpc converted to Myr^-1.",
    "energy": "E=sum H Gamma(|U|^2+|V|^2+cs^2|S|^2). The semidiscrete operator is skew-adjoint in this positive metric. S_edge=0 sets the pressure boundary energy flux to zero. This statement is limited to this solid-body no-gravity control.",
    "wave": "Same analytic sine density and cosine epicyclic-pressure velocities as analytic_wave.py: R=1..5 kpc, epsilon=.001, k=2pi/4 kpc^-1, initial U=V=0. No SBP2 modified-wavenumber formula is used.",
    "separation": "Spatial error uses expm(t A) versus the continuum solution at 2 Myr samples through 200 Myr. Temporal error uses production RK4 versus this same SBP4 semidiscrete solution. Expm one-step recurrence is checked against direct expm(200 A).",
    "order_guard": "Boundary derivative accuracy is 2, interior accuracy 4; a fourth-order global solution claim is not assumed. Report the measured max-norm and energy-norm spatial rates.",
    "reference": REFERENCE,
    "expm_documentation": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.expm.html",
    "context7": "Unavailable in the tool catalog; primary SBP paper and official SciPy documentation consulted."}


def control_settings(count):
    return BASE | {"nodes": count, "inner_kpc": 1., "outer_kpc": 5., "mode": 0, "sound_kms": SOUND,
                   "stellar_strength": 0., "duration_myr": DURATION}


def make_control(count):
    return evolution_operator(control_kernel(count), control_settings(count), 0.)


def metric(work):
    weight = work["norm_weights"]*work["background"]["mass_weight"]
    return np.r_[weight, weight, SOUND**2*weight[1:-1]]


def energy(state, weight):
    return float(np.vdot(state, weight*state).real)


def exact_rational_identity():
    radius = np.arange(17, dtype=float)
    convert = np.vectorize(lambda value: Fraction(float(value)).limit_denominator(10000))
    derivative, weight = convert(derivative_matrix(radius)), convert(norm_weights(radius))
    residual = weight[:, None]*derivative+derivative.T*weight[None, :]
    residual[0, 0] += 1
    residual[-1, -1] -= 1
    return {"nodes": 17, "nonzero_entries_in_exact_rational_SBP_residual": int(np.count_nonzero(residual)),
            "scope": "Rational reconstruction of the implemented h=1 stencil, denominator limit 10000; floating identity is checked independently on all control grids."}


def polynomial_errors(radius):
    derivative = derivative_matrix(radius)
    x = (radius-radius[0])/(radius[-1]-radius[0])
    matrix = derivative*(radius[-1]-radius[0])
    residuals = [matrix@x**power-(power*x**max(power-1, 0)) for power in range(5)]
    boundary = np.r_[np.arange(4), np.arange(len(x)-4, len(x))]
    return {"boundary_degrees_0_to_2": [float(np.max(abs(row[boundary]))) for row in residuals[:3]],
            "interior_degrees_0_to_4": [float(np.max(abs(row[4:-4]))) for row in residuals],
            "coordinate": "x=(R-Rin)/(Rout-Rin), derivative with respect to x"}


def algebraic_controls(count):
    work = make_control(count)
    derivative, weight = work["derivative"], work["norm_weights"]
    residual = weight[:, None]*derivative+derivative.T*weight[None, :]
    residual[0, 0] += 1
    residual[-1, -1] -= 1
    weighted = metric(work)[:, None]*work["matrix"]
    zero = rk4_step(0., np.zeros(3*count-2, complex), .25, work)
    return {"nodes": count, "SBP_max_absolute_residual": float(np.max(abs(residual))),
            "metric_minimum": float(np.min(metric(work))),
            "energy_skew_adjoint_relative_residual": float(np.max(abs(weighted+weighted.conj().T))/np.max(abs(weighted))),
            "polynomial_errors": polynomial_errors(work["radius"]),
            "zero_state_after_step": float(np.max(abs(zero))), "zero_forcing": float(np.max(abs(work["forcing"]))),
            "density_endpoints_after_step": float(np.max(abs(unpack_state(zero, count)["S"][[0, -1]])))}


def semidiscrete(count):
    work = make_control(count)
    initial, weight = exact_state(work, 0.), metric(work)
    propagator = expm(SAMPLE_MYR*work["matrix"])
    times, states = np.arange(0., DURATION+SAMPLE_MYR/2, SAMPLE_MYR), [initial]
    for _ in times[1:]:
        states.append(propagator@states[-1])
    direct = expm(DURATION*work["matrix"])@initial
    error = np.max(component_error(states[-1], direct, work))
    energies = [energy(state, weight)/energy(initial, weight)-1 for state in states]
    return {"work": work, "times": times, "states": np.asarray(states), "expm_direct_consistency": float(error),
            "max_expm_energy_drift": float(np.max(abs(np.asarray(energies))))}


def spatial_case(reference):
    work, states = reference["work"], reference["states"]
    expected = np.asarray([exact_state(work, time) for time in reference["times"]])
    errors = np.asarray([component_error(state, target, work) for state, target in zip(states, expected)])
    weight = metric(work)
    norm = energy(expected[0], weight)
    weighted = np.sqrt(np.sum(weight[None, :]*abs(states-expected)**2, axis=1)/norm)
    return {"nodes": len(work["radius"]), "max_scaled_U_V_S": np.max(errors, axis=0).tolist(),
            "max_normalized_energy_norm_error": float(np.max(weighted)),
            "max_expm_energy_drift": reference["max_expm_energy_drift"],
            "expm_direct_consistency": reference["expm_direct_consistency"],
            "history": np.c_[reference["times"], errors, weighted]}


def temporal_case(reference, step):
    work, weight = reference["work"], metric(reference["work"])
    state, histories = reference["states"][0].copy(), []
    initial_energy = energy(state, weight)
    stride = int(round(SAMPLE_MYR/step))
    drift = 0.
    for index in range(int(round(DURATION/step))):
        state = rk4_step(index*step, state, step, work)
        drift = max(drift, abs(energy(state, weight)/initial_energy-1))
        if (index+1) % stride == 0:
            expected = reference["states"][(index+1)//stride]
            histories.append([(index+1)*step, *component_error(state, expected, work)])
    history = np.asarray(histories)
    return {"nodes": len(work["radius"]), "step_myr": step, "max_scaled_U_V_S": np.max(history[:, 1:], axis=0).tolist(),
            "max_relative_energy_drift_all_steps": drift, "history": history,
            "density_endpoints_final": float(np.max(abs(unpack_state(state, len(work["radius"]))["S"][[0, -1]])))}


def convergence(spatial, temporal):
    errors = {"spatial_max_norm": [max(row["max_scaled_U_V_S"]) for row in spatial],
              "spatial_energy_norm": [row["max_normalized_energy_norm_error"] for row in spatial],
              "temporal_max_norm": [max(row["max_scaled_U_V_S"]) for row in temporal]}
    orders = {key: np.log2(np.asarray(value[:-1])/value[1:]).tolist() for key, value in errors.items()}
    return {"errors": errors, "observed_orders": orders,
            "error_scales": "U,V divided by cs*epsilon; S divided by epsilon. Energy norm divided by initial state energy norm. Max over 2 Myr samples through 200 Myr."}


def validation(algebraic, exact, spatial, temporal, compared):
    basic = [row[key] for row in algebraic for key in ("SBP_max_absolute_residual", "energy_skew_adjoint_relative_residual", "zero_state_after_step", "zero_forcing", "density_endpoints_after_step")]
    polynomial = [value for row in algebraic for key in ("boundary_degrees_0_to_2", "interior_degrees_0_to_4") for value in row["polynomial_errors"][key]]
    checks = {"exact_rational_SBP": exact["nonzero_entries_in_exact_rational_SBP_residual"] == 0,
              "floating_algebra_and_BC": max(basic) < 1e-12, "polynomial_exactness": max(polynomial) < 1e-11,
              "positive_metric": min(row["metric_minimum"] for row in algebraic) > 0,
              "expm_energy_and_reference": max(max(row["max_expm_energy_drift"], row["expm_direct_consistency"]) for row in spatial) < 1e-10,
              "RK4_energy_drift": max(row["max_relative_energy_drift_all_steps"] for row in temporal) < 1e-6,
              "RK4_order": min(compared["observed_orders"]["temporal_max_norm"]) > 3.8,
              "spatial_improves_beyond_second_order": min(compared["observed_orders"]["spatial_max_norm"]) > 2.5}
    return {"checks": checks, "all_pass": all(checks.values()),
            "scope": "Only the stated no-gravity analytical control and the SBP operator identities; these are not convergence or stability gates for the galaxy calculation."}


def corotation_control():
    kernel = control_kernel(65)
    settings = control_settings(65) | {"mode": 2}
    center = evolution_operator(kernel, settings, OMEGA)
    epsilon = 1e-6
    plus = evolution_operator(kernel, settings, OMEGA+epsilon)
    minus = evolution_operator(kernel, settings, OMEGA-epsilon)
    limit = (plus["matrix"]-minus["matrix"])/(2*epsilon)
    exact = 2j*KMS_KPC_TO_MYR*np.eye(len(limit))
    zero = np.zeros(len(center["forcing"]), complex)
    return {"mode": 2, "pattern_kms_kpc": OMEGA, "all_radii_at_corotation": True,
            "finite_operator": bool(np.all(np.isfinite(center["matrix"]))),
            "zero_state_after_step": float(np.max(abs(rk4_step(0., zero, .25, center)))),
            "pattern_derivative_relative_error": float(np.max(abs(limit-exact))/np.max(abs(exact))),
            "scope": "Regular finite initial-value operator and the correct advection sign at Omega=Omega_p; no stationary corotation solution or global stability claim."}


def forcing_control():
    kernel = control_kernel(65)
    amplitude = .7
    kernel["star_phi"] = amplitude*kernel["radius"]*(1+.3j)
    work = evolution_operator(kernel, control_settings(65) | {"mode": 2}, OMEGA)
    expected = -KMS_KPC_TO_MYR*amplitude*(1+.3j)*np.r_[np.ones(65), 2j*np.ones(65), np.zeros(63)]
    return {"relative_linear_potential_acceleration_error": float(np.max(abs(work["forcing"]-expected))/np.max(abs(expected))),
            "scope": "Phi_star=a R: radial acceleration -a and azimuthal -im a, including complex phase and Myr conversion."}


def save_histories(spatial, temporal):
    for row in spatial:
        np.savetxt(OUTPUT/("controls_sbp42_spatial_n"+str(row["nodes"])+".csv"), row.pop("history"), delimiter=",", comments="",
                   header="time_myr,continuum_U,continuum_V,continuum_S,normalized_energy_norm_error")
    for row in temporal:
        suffix = str(row["step_myr"]).replace(".", "p")
        np.savetxt(OUTPUT/("controls_sbp42_temporal_dt"+suffix+".csv"), row.pop("history"), delimiter=",", comments="",
                   header="time_myr,semidiscrete_U,semidiscrete_V,semidiscrete_S")


def primary_report(spatial, temporal):
    algebraic, exact = [algebraic_controls(count) for count in (9, 65, 129, 257)], exact_rational_identity()
    compared = convergence(spatial, temporal)
    checked = validation(algebraic, exact, spatial, temporal, compared)
    corotation, forcing = corotation_control(), forcing_control()
    checked["checks"].update({"corotation_regular_and_correct_phase": corotation["finite_operator"] and corotation["pattern_derivative_relative_error"] < 1e-8,
                              "forcing_sign_and_units": forcing["relative_linear_potential_acceleration_error"] < 1e-12})
    checked["all_pass"] = all(checked["checks"].values())
    return {"scope": SCOPE, "fluid_scheme": SCHEME, "algebraic": algebraic, "exact_rational": exact,
            "spatial": spatial, "temporal": temporal, "convergence": compared, "validation": checked,
            "corotation": corotation, "forcing": forcing, "production_operator_sha256_n257": operator_digest(make_control(257))}


def run():
    started = perf_counter()
    OUTPUT.mkdir(exist_ok=True)
    references = [semidiscrete(count) for count in (65, 129, 257)]
    spatial = [spatial_case(value) for value in references]
    temporal = [temporal_case(references[-1], step) for step in (1., .5, .25)]
    report = primary_report(spatial, temporal)
    save_histories(spatial, temporal)
    report.update({"runtime_seconds": perf_counter()-started,
                   "dynamics_sha256": hashlib.sha256((Path(__file__).parent/"dynamics.py").read_bytes()).hexdigest()})
    (OUTPUT/"controls_sbp42.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("validation", "convergence", "runtime_seconds")}))


if __name__ == "__main__":
    run()
