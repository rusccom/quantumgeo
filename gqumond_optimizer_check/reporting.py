"""Small artifacts retaining data/prior decomposition and stopping metadata."""
import csv
import json

import numpy as np

from gqumond_optimizer_check.inputs import OUTPUT


def save_json(name, result):
    def convert(value):
        return value.tolist() if isinstance(value, np.ndarray) else value.item()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(result, indent=2, default=convert, allow_nan=False), encoding="utf-8")


def save_slices(result):
    rows = [row | {"grid": label} for label, section in result["slices"].items()
            for row in section["rows"]]
    with (OUTPUT / "slices.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compact_exact(record):
    keys = ("objective", "data_chi2", "prior_chi2", "values")
    return {key: record[key] for key in keys} | {"galaxies": [
        {key: galaxy[key] for key in ("name", "data_chi2", "parameters")}
        for galaxy in record["galaxies"]]}


def curve_changes(verification):
    original = verification["candidates"]["original"]["galaxies"]
    final = verification["candidates"][verification["best_direct_label"]]["galaxies"]
    return [{"name": first["name"], "max_velocity_change_km_s": float(np.max(np.abs(
        np.asarray(second["velocity_nominal_projection_km_s"]) - first["velocity_nominal_projection_km_s"]))) }
            for first, second in zip(original, final)]


def summary(result):
    verification = result["direct_verification"]
    candidates = {label: compact_exact(row) for label, row in verification["candidates"].items()}
    return {"original_stopping": result["original_stopping"], "candidates": candidates,
            "knot_diagnostic": result["knot_diagnostic"],
            "best_direct_label": verification["best_direct_label"],
            "direct_improvement": verification["direct_improvement"],
            "best_direct_curve_changes": curve_changes(verification),
            "optimality_caution": "Reported optimality uses bound scaling; old 13-coordinate and new narrower five-coordinate values are not directly comparable.",
            "conclusion": "A positive improvement establishes an available local descent only; this restricted continuation neither proves the best possible fit nor repairs observational systematics.",
            "scope": result["scope"]}
