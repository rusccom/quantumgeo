"""Analytic identities; these do not turn the temperature ansatz into a field theory."""
import sympy as sp


def clausius_relations():
    kappa, H, a = sp.symbols("kappa H a", positive=True)
    temperature = sp.sqrt(a ** 2 + H ** 2) / (2 * sp.pi)
    mu = a / sp.sqrt(a ** 2 + H ** 2)
    factor = kappa / sp.sqrt(kappa ** 2 + H ** 2)
    return {"units": "hbar=c=k_B=1; H is constant de Sitter curvature scale",
            "temperature": str(temperature), "mu": str(mu),
            "two_pi_dT_da_minus_mu": str(sp.simplify(2 * sp.pi * sp.diff(temperature, a) - mu)),
            "naive_focusing_multiplier": str(factor),
            "normalization_derivative": str(sp.simplify(sp.diff(factor, kappa))),
            "GR_limit_H_to_zero": str(sp.limit(factor, H, 0, dir="+")),
            "scope": "Only changing T while fixing the Jacobson heat flux and area entropy; not a valid completed equation."}


def aqual_action():
    X, x = sp.symbols("X x", positive=True)
    F = sp.sqrt(X * (1 + X)) - sp.asinh(sp.sqrt(X))
    mu = x / sp.sqrt(1 + x ** 2)
    logarithmic = sp.simplify(x * sp.diff(mu, x) / mu)
    longitudinal = sp.simplify(mu + x * sp.diff(mu, x))
    return {"X": "|grad(Phi)|^2/a0^2", "F": str(F),
            "action": "S = integral[-a0^2*F(X)/(8*pi*G) - rho*Phi] dt d^3x",
            "Fprime_minus_mu_sqrtX": str(sp.simplify(sp.diff(F, X) - sp.sqrt(X / (1 + X)))),
            "mu": str(mu), "logarithmic_derivative": str(logarithmic),
            "transverse_eigenvalue": str(mu), "longitudinal_eigenvalue": str(longitudinal),
            "F_deep_coefficient": str(sp.limit(F / X ** sp.Rational(3, 2), X, 0, dir="+")),
            "F_Newtonian_coefficient": str(sp.limit(F / X, X, sp.oo)),
            "equation": "div[mu(|grad(Phi)|/a0)*grad(Phi)] = 4*pi*G*rho",
            "static_ellipticity": "Eigenvalues positive at x>0 and degenerate at x=0; no relativistic stability claim."}


def external_response(eta):
    mu = eta / (1 + eta ** 2) ** 0.5
    logarithmic = 1 / (1 + eta ** 2)
    return {"eta_physical": eta, "mu_e": mu, "L_e": logarithmic,
            "transverse_operator_coefficient": mu,
            "parallel_operator_coefficient": mu * (1 + logarithmic),
            "parallel_to_transverse_operator_ratio": 1 + logarithmic,
            "linearized_equation": "mu_e*[Laplacian(phi) + L_e*(e_hat dot grad)^2 phi] = 4*pi*G*rho",
            "validity": "Internal field much smaller than external field; not the Saturn/inner Solar System regime.",
            "no_EFE_scope": "Within this action class, invariance under every uniform external field for arbitrary sources requires constant mu."}


def normalization_scan():
    ratios = [0.1, 0.5, 1.0, 2.0, 10.0, 100.0]
    return [{"kappa_over_H": ratio, "naive_focusing_multiplier": ratio / (1 + ratio ** 2) ** 0.5,
             "reciprocal_multiplier": (1 + ratio ** 2) ** 0.5 / ratio} for ratio in ratios]
