"""Driver with per-task checkpointing: every finished task -> results/<key>.npz.
Usage: python run_experiments.py [smoke]"""
import os
import sys
import time
import numpy as np

from chain import gue_matrix, gue_spectrum, random_chain_H
from spec_match import spec_match, continuation_step

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LEFT_NS = (3, 4, 5, 6, 7, 8, 9, 10)
LAMBDAS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05,
           0.1, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
DIAGNOSTICS = ("success", "message", "nit", "grad_norm", "attempts",
               "valid_runs", "successful_runs")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def done(key):
    path = os.path.join(RESULTS, key + ".npz")
    if not os.path.exists(path):
        return False
    with np.load(path) as checkpoint:
        return all(name in checkpoint.files for name in DIAGNOSTICS)


def save(key, **arrs):
    np.savez(os.path.join(RESULTS, key + ".npz"), **arrs)
    log(f"saved {key}: rel={arrs.get('rel'):.3e}")


def checkpoint(result, **metadata):
    fields = ("rel", "fun", "J") + DIAGNOSTICS
    data = {name: result[name] for name in fields}
    data.update(metadata)
    return data


def opts_for(n):
    restarts = {8: 4, 9: 3, 10: 2}.get(n, 6)
    maxiter = {9: 700, 10: 500}.get(n, 1000)
    return {"restarts": restarts, "maxiter": maxiter, "seed": n}


def run_gue_targets(n):
    n_samples = 3 if n <= 8 else 2
    for s in range(n_samples):
        key = f"left_n{n}_gue_s{s}"
        if done(key):
            continue
        spec = gue_spectrum(2 ** n, np.random.default_rng(100 * n + s))
        r = spec_match(spec, n, opts_for(n))
        save(key, **checkpoint(r, n=n))


def run_chain_targets(n):
    _, J_true = random_chain_H(n, np.random.default_rng(7000 + n))
    spec = None
    for mode, informed in (("rand", None), ("informed", J_true)):
        key = f"left_n{n}_chain_{mode}"
        if done(key):
            continue
        if spec is None:
            H, _ = random_chain_H(n, np.random.default_rng(7000 + n))
            spec = np.linalg.eigvalsh(H)
        r = spec_match(spec, n, opts_for(n), informed_J=informed)
        save(key, **checkpoint(r, n=n))


def run_lambda_scan(n):
    rng = np.random.default_rng(9000 + n)
    Hc, J0 = random_chain_H(n, rng)
    G = gue_matrix(2 ** n, rng)
    J_warm, d = J0, 2 ** n
    for i, lam in enumerate(LAMBDAS):
        key = f"lam_n{n}_i{i:02d}"
        spec = np.sort(np.linalg.eigvalsh((1 - lam) * Hc + lam * G))
        spec = spec / np.linalg.norm(spec)
        if done(key):
            with np.load(os.path.join(RESULTS, key + ".npz")) as checkpoint_file:
                J_warm = checkpoint_file["J"].copy()
            continue
        r = continuation_step(spec, n, J_warm, maxiter=800)
        delta = (spec[-1] - spec[0]) / (d - 1)
        fields = checkpoint(r, n=n, lam=lam,
                            per_level_over_delta=np.sqrt(r["fun"] / d) / delta)
        save(key, **fields)
        J_warm = r["J"]


def smoke():
    spec = gue_spectrum(2 ** 4, np.random.default_rng(1))
    t0 = time.time()
    r = spec_match(spec, 4, {"restarts": 2, "maxiter": 300, "seed": 0})
    status = "converged" if r["success"] else "not converged"
    log(f"smoke n=4 rel={r['rel']:.3e}, grad={r['grad_norm']:.3e}, "
        f"{status} in {time.time() - t0:.1f}s: {r['message']}")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    if "smoke" in sys.argv:
        smoke()
        return
    for n in LEFT_NS:
        log(f"--- left panel n={n} ---")
        run_chain_targets(n)
        run_gue_targets(n)
    for n in (7, 8, 9):
        log(f"--- lambda scan n={n} ---")
        run_lambda_scan(n)
    log("ALL DONE")


if __name__ == "__main__":
    main()
