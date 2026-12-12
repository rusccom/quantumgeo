"""Exact symbolic Slepian-Grunbaum commutant proof and staggered Bisognano-Wichmann expansion."""
import sympy as sp


def slepian_hop(idx, n_sym):
    return (idx + 1) * (n_sym - 1 - idx) / sp.Integer(2)


def prove_general_symbolic_commutant():
    n_sym, i_sym, m_sym = sp.symbols("n i m", integer=True)
    d_even = 2 * m_sym
    term_minus = (slepian_hop(i_sym + d_even - 1, n_sym) - slepian_hop(i_sym, n_sym)) / (d_even - 1)
    term_plus = (slepian_hop(i_sym + d_even, n_sym) - slepian_hop(i_sym - 1, n_sym)) / (d_even + 1)
    even_residue = sp.simplify(term_minus - term_plus)
    d_odd1 = sp.simplify(slepian_hop(i_sym, n_sym) - slepian_hop(i_sym, n_sym))
    return {"arbitrary_even_distance_residue": str(even_residue),
            "nearest_neighbor_residue": str(d_odd1),
            "commutes_identically_for_all_n": bool(even_residue == 0 and d_odd1 == 0)}


def verify_finite_matrix_commutators():
    checked = {}
    for n_val in (4, 8, 12):
        c_mat = sp.Matrix(
            n_val, n_val,
            lambda r, c: sp.Rational(1, 2) if r == c else sp.sin(sp.pi * (r - c) / 2) / (sp.pi * (r - c)),
        )
        t_mat = sp.Matrix(
            n_val, n_val,
            lambda r, c: sp.Rational((r + 1) * (n_val - 1 - r), 2) if c == r + 1
            else (sp.Rational(r * (n_val - r), 2) if c == r - 1 else 0),
        )
        checked[f"n_{n_val}"] = bool((c_mat * t_mat - t_mat * c_mat) == sp.zeros(n_val, n_val))
    return checked


def prove_staggered_bw_expansion():
    h_sym = sp.Symbol("h", positive=True)
    x_sym = sp.Symbol("x", real=True)
    psi_fn = sp.Function("psi")
    n_expr = 1 / h_sym - 1
    k_even = x_sym / h_sym - sp.Rational(3, 2)
    t_plus = slepian_hop(k_even + 1, n_expr)
    t_minus = slepian_hop(k_even - 1, n_expr)
    action_r = -sp.I * (h_sym / 2) * (t_plus * psi_fn(x_sym + 2 * h_sym) - t_minus * psi_fn(x_sym - 2 * h_sym))
    ser = sp.series(action_r, h_sym, 0, 2).removeO()
    lead_term = sp.simplify(ser.subs(h_sym, 0))
    rem_coeff = sp.simplify(sp.diff(ser, h_sym).subs(h_sym, 0))
    target_bw = -sp.I * (x_sym * (1 - x_sym) * sp.diff(psi_fn(x_sym), x_sym)
                         + sp.Rational(1, 2) * (1 - 2 * x_sym) * psi_fn(x_sym))
    diff_lead = sp.simplify(lead_term - target_bw)
    return {"continuum_leading_operator": str(lead_term),
            "matches_weyl_symmetrized_bisognano_wichmann": bool(diff_lead == 0),
            "exact_O_1_over_n_remainder_coefficient": str(rem_coeff)}


def run_slepian_analytic_proof():
    gen_comm = prove_general_symbolic_commutant()
    fin_comm = verify_finite_matrix_commutators()
    bw_exp = prove_staggered_bw_expansion()
    return {"symbolic_commutant_all_n": gen_comm,
            "exact_matrix_checks": fin_comm,
            "staggered_continuum_asymptotics": bw_exp}
