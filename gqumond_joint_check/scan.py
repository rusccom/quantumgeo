"""Broad shared-parameter scan and bounded local refinement."""
import numpy as np
from scipy.optimize import minimize

from gqumond_joint_check import galaxy, solar


def evaluate(state, scale, length_pc):
    rows = [galaxy.evaluate(bank, float(scale), float(length_pc)) for bank in state["banks"]]
    sun = solar.evaluate(state["solar"], float(scale), float(length_pc))
    data = sum(row["data_chi2"] for row in rows)
    return {"a0_m_s2": float(scale * 1e-10), "ell_pc": float(length_pc), "galaxies": rows,
            "data_chi2": data, "solar": sun, "conditional_objective": data + sun["solar_chi2"],
            "constant_prior_chi2": state["prior_chi2"]}


def parameter_grid(reference):
    scales = np.unique(np.r_[np.linspace(.3, 3., 10), reference["values"][0]])
    lengths = np.array([0., .03, .1, .3, 1., 3., 10., 30., 100., 300., 1000., 3000., 10000.])
    return scales, lengths


def broad_scan(state, reference, checkpoint):
    scales, lengths = parameter_grid(reference)
    rows = []
    for scale in scales:
        rows.extend(evaluate(state, scale, length) for length in lengths)
        checkpoint(rows)
        best = min(rows, key=lambda row: row["conditional_objective"])
        print(f"Scanned a0={scale:.6g}e-10; best J={best['conditional_objective']:.6f}, ell={best['ell_pc']:.6g} pc", flush=True)
    return rows


def objective(log_values, state):
    scale, length = np.exp(log_values)
    try:
        return evaluate(state, scale, length)["conditional_objective"]
    except ValueError:
        return 1e30


def refine(state, seed):
    start = np.log([seed["a0_m_s2"] / 1e-10, max(seed["ell_pc"], .03)])
    bounds = [(np.log(.3), np.log(3.)), (np.log(.03), np.log(10000.))]
    fit = minimize(objective, start, args=(state,), method="L-BFGS-B", bounds=bounds, jac="3-point",
                   options={"maxiter": 35, "ftol": 1e-9, "gtol": 1e-4, "finite_diff_rel_step": 1e-4})
    result = evaluate(state, *np.exp(fit.x))
    result["optimizer"] = {"success": bool(fit.success), "message": str(fit.message),
                           "nfev": int(fit.nfev), "seed_a0": seed["a0_m_s2"], "seed_ell_pc": seed["ell_pc"]}
    print(f"Refinement J={result['conditional_objective']:.6f}; a0={result['a0_m_s2']:.8g}; ell={result['ell_pc']:.6g}", flush=True)
    return result


def refinements(state, rows):
    best = min(rows, key=lambda row: row["conditional_objective"])
    small = min((row for row in rows if 0 < row["ell_pc"] <= 1), key=lambda row: row["conditional_objective"])
    return [refine(state, seed) for seed in (best, small)]


def candidates(state, reference, refined):
    best = min(refined, key=lambda row: row["conditional_objective"])
    scale = reference["values"][0]
    specifications = [("best", best["a0_m_s2"] / 1e-10, best["ell_pc"]),
                      ("reference_ell_0", scale, 0.), ("reference_ell_0_1", scale, .1),
                      ("best_a0_ell_0", best["a0_m_s2"] / 1e-10, 0.)]
    return [evaluate(state, a0, ell) | {"label": label} for label, a0, ell in specifications]
