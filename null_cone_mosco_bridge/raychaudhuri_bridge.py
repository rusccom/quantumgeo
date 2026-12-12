"""Symbolic and analytical bridge: modular boost + Chandrasekaran null-cone Raychaudhuri focusing."""
import sympy as sp


def symbolic_raychaudhuri_minimum():
    j_sym, s_sym, k_sym = sp.symbols("j s k", positive=True)
    q_mode = j_sym * (j_sym + 1) / (s_sym * k_sym) + k_sym / (8 * s_sym)
    dq_dk = sp.diff(q_mode, k_sym)
    k_opt = sp.solve(dq_dk, k_sym)[0]
    q_min = sp.simplify(q_mode.subs(k_sym, k_opt))
    return {"optimal_k": str(k_opt), "min_focusing_cost_Q_j": str(q_min),
            "positive_for_positive_j_and_s": q_min.is_positive}


def dimension_selection_table():
    d_sym = sp.Symbol("D", integer=True, positive=True)
    shear_dof = sp.simplify(d_sym * (d_sym - 3) / 2)
    maxwell_trace = 4 - d_sym
    rows = []
    for dim_val in (2, 3, 4, 5, 6):
        n_shear = max(0, int(shear_dof.subs(d_sym, dim_val)))
        tr_coeff = int(maxwell_trace.subs(d_sym, dim_val))
        rows.append({
            "spacetime_D": dim_val,
            "spatial_d": dim_val - 1,
            "null_shear_polarizations": n_shear,
            "nonzero_shear_count": n_shear > 0,
            "maxwell_stress_trace_factor": tr_coeff,
            "vanishing_maxwell_trace_factor": tr_coeff == 0,
            "passes_both_quantum_gravity_filters": (n_shear > 0) and (tr_coeff == 0),
        })
    return rows


def run_raychaudhuri_bridge():
    table = dimension_selection_table()
    unique_d = [r["spacetime_D"] for r in table if r["passes_both_quantum_gravity_filters"]]
    return {
        "papers_bridged": ["arXiv:2611.34924 (Chandrasekaran)", "arXiv:2612.09766 (Casini & Saba)"],
        "symbolic_mode_focusing": symbolic_raychaudhuri_minimum(),
        "spacetime_dimension_table": table,
        "assumption": "Requiring zero Maxwell trace factor already imposes 4-D=0.",
        "dimensions_passing_assumed_filters": unique_d,
    }
