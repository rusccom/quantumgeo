"""Sensitivity to sampling density and projection on the same observed fields."""
import json

import numpy as np

from gqumond_disk_check.run import save_json
from gqumond_kinematics_check.cube_velocity import extract_peaks, peak_map
from gqumond_kinematics_check.map_loader import RESULTS, default_geometry, load_map
from gqumond_kinematics_check.ring_analysis import analyze_dataset, masked_moment
from gqumond_kinematics_check.theory_projection import projected_theory


def comparison(first, second):
    other = {row["ring_index"]: row for row in second["rings"] if row["status"] == "ok"}
    rows = [row for row in first["rings"] if row["status"] == "ok" and row["ring_index"] in other]
    rows = [row for row in rows if 2 <= row["radius_arcsec"] * 3.16e3 / 206264.80624709636 <= 4]
    values = [other[row["ring_index"]]["circular"]["coefficients_kms"]["c1"] - row["circular"]["coefficients_kms"]["c1"] for row in rows]
    return {"ring_count": len(values), "mean_c1_change_kms": float(np.mean(values)),
            "max_absolute_c1_change_kms": float(np.max(np.abs(values))), "c1_change_kms": values}


def coarse_sampling():
    sky = load_map("NA", 12)
    peak = peak_map(sky, extract_peaks(sky), 8)
    fixed = {"fit_tilt": False}
    return [analyze_dataset("moment1_natural", sky, fixed), analyze_dataset("peak_snr8", peak, fixed),
            analyze_dataset("moment1_matched_snr8", masked_moment(sky, peak), fixed),
            analyze_dataset("theory_matched_snr8", projected_theory(peak, default_geometry()), fixed)]


def main():
    reference = json.loads((RESULTS / "ring_analysis.json").read_text())
    reference = {row["id"]: row for row in reference["datasets"]}
    datasets = coarse_sampling()
    checks = {row["id"]: comparison(reference[row["id"]], row) for row in datasets}
    result = {"reference_stride_pixels": 8, "changed_stride_pixels": 12, "datasets": datasets,
              "inner_2_to_4_kpc_comparisons": checks,
              "scope": "Sampling/selection sensitivity on real spatially correlated spectra; the resulting shifts are not standard errors or an independent realization."}
    save_json(RESULTS / "sampling_check.json", result)
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
