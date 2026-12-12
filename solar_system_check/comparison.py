"""Sensitivity comparison, explicitly without a Gaussian likelihood."""
import json

from inputs import DATA


def load_observations():
    return json.loads((DATA / "observations.json").read_text(encoding="utf-8"))


def comparison_row(predicted, observed):
    center = observed["center_mas_cy"]
    width = observed["halfwidth_mas_cy"]
    envelope = abs(center) + width
    value = abs(predicted["precession_mas_cy"])
    return {"planet": predicted["planet"], "model": predicted["model"],
            "source": observed["source"],
            "prediction_mas_cy": predicted["precession_mas_cy"],
            "center_mas_cy": center, "halfwidth_mas_cy": width,
            "magnitude_envelope_mas_cy": envelope,
            "magnitude_ratio_not_sigma": value / envelope}


def compare(predictions, observations):
    rows = []
    for predicted in predictions:
        relevant = [r for r in observations if r["planet"] == predicted["planet"]]
        rows.extend(comparison_row(predicted, observed) for observed in relevant)
    return rows


def dt_scale_screening(rows, scale):
    return [{"planet": row["planet"], "source": row["source"],
             "scale_envelope_m_s2": scale / row["magnitude_ratio_not_sigma"],
             "required_suppression_factor": row["magnitude_ratio_not_sigma"],
             "interpretation": "High-acceleration sensitivity estimate; not a confidence limit"}
            for row in rows if row["model"] == "dt"]
