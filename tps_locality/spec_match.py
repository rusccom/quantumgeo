"""Local spectrum matching against a nearest-neighbor chain H(J)."""
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

from pauli import chain_param_strings
from chain import build_scatter, make_H_fn

jax.config.update("jax_enable_x64", True)


def make_value_grad(target_spec, n):
    """Returns (vg, P, d): vg(J) -> (sum sq spectral error, grad)."""
    scatter = build_scatter(n, chain_param_strings(n))
    H_of_J, P, d = make_H_fn(scatter)
    lt = jnp.array(np.sort(np.asarray(target_spec)))

    @jax.jit
    def obj(J):
        ev = jnp.linalg.eigvalsh(H_of_J(J))
        delta = ev - lt
        return jnp.sum(delta * delta)

    return jax.jit(jax.value_and_grad(obj)), P, d


def _scipy_fun(vg):
    def f(x):
        val, grad = vg(jnp.array(x))
        return float(val), np.asarray(grad, dtype=np.float64)
    return f


def _finite_result(result):
    if getattr(result, "jac", None) is None:
        return False
    grad = np.asarray(result.jac, dtype=np.float64)
    return (np.isfinite(result.fun) and result.fun >= 0
            and np.all(np.isfinite(result.x))
            and np.all(np.isfinite(grad)))


def _result_data(result):
    grad = np.asarray(result.jac, dtype=np.float64)
    return {"fun": float(result.fun), "J": np.asarray(result.x),
            "success": bool(result.success), "message": str(result.message),
            "nit": int(result.nit), "grad_norm": float(np.linalg.norm(grad))}


def run_lbfgs(vg, x0, maxiter):
    res = minimize(_scipy_fun(vg), x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "ftol": 1e-18, "gtol": 1e-14})
    return _result_data(res) if _finite_result(res) else None


def _best_finite(vg, inits, maxiter):
    results = []
    for x0 in inits:
        result = run_lbfgs(vg, np.asarray(x0, dtype=np.float64), maxiter)
        if result is not None:
            results.append(result)
    if not results:
        raise RuntimeError("all L-BFGS-B runs returned non-finite results")
    best = min(results, key=lambda result: result["fun"])
    best["attempts"] = len(inits)
    best["valid_runs"] = len(results)
    best["successful_runs"] = sum(result["success"] for result in results)
    return best


def _with_relative_error(result, target_spec):
    nrm = target_norm(target_spec)
    result["rel"] = float(np.sqrt(result["fun"]) / nrm)
    return result


def target_norm(target_spec):
    values = np.asarray(target_spec, dtype=float)
    norm = float(np.linalg.norm(values))
    if not np.all(np.isfinite(values)) or not np.isfinite(norm) or norm == 0:
        raise ValueError("target spectrum must be finite with non-zero norm")
    return norm


def spec_match(target_spec, n, opts, informed_J=None):
    """min_J ||sort(eig(H_chain(J))) - target||. opts: dict(restarts, maxiter, seed).
    Returns the best finite local-search upper bound and solver diagnostics."""
    nrm = target_norm(target_spec)
    vg, param_count, _ = make_value_grad(target_spec, n)
    rng = np.random.default_rng(opts.get("seed", 0))
    inits = [informed_J] if informed_J is not None else []
    inits += [rng.standard_normal(param_count) * (nrm / np.sqrt(param_count))
              for _ in range(opts["restarts"])]
    return _with_relative_error(_best_finite(vg, inits, opts["maxiter"]),
                                target_spec)


def continuation_step(target_spec, n, J_warm, maxiter):
    """Return one finite continuation upper bound and solver diagnostics."""
    target_norm(target_spec)
    vg, _, _ = make_value_grad(target_spec, n)
    result = _best_finite(vg, [J_warm], maxiter)
    return _with_relative_error(result, target_spec)
