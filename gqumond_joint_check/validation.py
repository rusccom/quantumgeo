"""Resolve promising candidates on finer grids and an enlarged domain."""
import gc
import numpy as np

from gqumond_joint_check import galaxy, solar
from gqumond_joint_check.scan import evaluate


def difference(before, after, reference):
    rows = []
    for old, new, saved in zip(before["galaxies"], after["galaxies"], reference["galaxies"]):
        delta = np.asarray(new["velocity_km_s"]) - old["velocity_km_s"]
        error = np.asarray(saved["observations"]["error_kms"])
        rows.append({"name": new["name"], "max_velocity_change_km_s": float(np.max(np.abs(delta))),
                     "max_velocity_change_over_sigma": float(np.max(np.abs(delta) / error))})
    return {"galaxies": rows, "data_chi2_change": after["data_chi2"] - before["data_chi2"],
            "within_target": all(row["max_velocity_change_over_sigma"] < .1 for row in rows)}


def level_results(state, candidates):
    return [evaluate(state, row["a0_m_s2"] / 1e-10, row["ell_pc"]) | {"label": row["label"]}
            for row in candidates]


def validate(data, candidates, grids):
    results = {"coarse": candidates}
    state = {"solar": data["solar"], "prior_chi2": data["reference"]["prior_chi2"]}
    for label in ("nominal", "fine", "domain"):
        state["banks"] = galaxy.contexts(data["reference"], grids[label])
        results[label] = level_results(state, candidates)
        del state["banks"]
        gc.collect()
        print("Finished candidate validation: " + label, flush=True)
    results["fine_vs_nominal"] = comparisons(results, "nominal", "fine", data["reference"])
    results["domain_vs_nominal"] = comparisons(results, "nominal", "domain", data["reference"])
    return results


def comparisons(results, first, second, reference):
    return [difference(a, b, reference) | {"label": a["label"]}
            for a, b in zip(results[first], results[second])]


def solar_checks(data, candidates):
    return [{"label": row["label"], "a0_m_s2": row["a0_m_s2"], "ell_pc": row["ell_pc"],
             "variants": solar.sensitivity(data["solar"], row["a0_m_s2"] / 1e-10, row["ell_pc"])}
            for row in candidates]
