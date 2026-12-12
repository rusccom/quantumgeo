"""Analytic derivatives of the all-ones response for real pair rotations."""

import numpy as np
from scipy.optimize import minimize

from .program import PLAN, rotations


def damp(matrix, j, q):
    a, b = matrix[j, j], matrix[j+1, j+1]
    matrix[j:j+2] *= q
    matrix[:, j:j+2] *= q
    matrix[j, j], matrix[j+1, j+1] = a, b


def rotate(matrix, j, v):
    rows = matrix[j:j+2]
    rows[:] = v @ rows
    cols = matrix[:, j:j+2]
    cols[:] = cols @ v.conj().T


def objective(angles, edges, width, error):
    matrix = np.zeros((width, width))
    matrix[width // 2, width // 2] = 1
    gates = rotations(angles)
    history = np.empty((len(edges), 2, width))
    for k, j in enumerate(edges):
        damp(matrix, j, 1 - error)
        rotate(matrix, j, gates[k])
        history[k] = matrix[j:j+2]
    target = np.ones_like(matrix)
    gradient = np.empty_like(angles)
    for k in reversed(range(len(edges))):
        j = edges[k]
        a, b = history[k]
        gradient[k] = 2 * (target[j+1] @ a - target[j] @ b)
        rotate(target, j, gates[k].T)
        damp(target, j, 1 - error)
    return -float(matrix.sum()), -gradient


def fit(start, args):
    initial = -objective(start, *args)[0]
    result = minimize(objective, start, args=args, jac=True, method="L-BFGS-B",
                      options=dict(maxiter=PLAN["iterations"]))
    if result.status not in (0, 1) or not np.isfinite(result.fun):
        raise ArithmeticError(result.message)
    chosen = result.x if -result.fun > initial else start
    return chosen, dict(initial=initial, final=float(-result.fun), iterations=int(result.nit),
                        status=str(result.message), limit=bool(result.status == 1))


def select(edges, anchor, width, error, schedule):
    args = (edges, width, error)
    rng = np.random.default_rng([PLAN["seed"], width, PLAN["noise"].index(error), len(edges)])
    starts = [rng.uniform(-np.pi, np.pi, len(edges)), anchor + rng.normal(0, .06, len(edges))]
    runs = [fit(start, args) for start in starts]
    choices = [(max(r["initial"], r["final"]), k, x) for k, (x, r) in enumerate(runs)]
    if schedule == "rounds":
        choices.append((-objective(anchor, *args)[0], 2, anchor))
    score, index, solution = max(choices, key=lambda x: x[0])
    return solution, dict(score=score, selected=["random", "near", "embedded"][index],
                          runs=[r for _, r in runs])
