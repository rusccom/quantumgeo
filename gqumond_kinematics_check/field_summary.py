"""Describe measured field changes without assigning unprovided likelihoods."""
import json

import numpy as np

from gqumond_disk_check.run import save_json
from gqumond_kinematics_check.map_loader import DATA, RESULTS


def load_json(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


def usable_rows(dataset, bounds=(2, 4)):
    rows = [row for row in dataset["rings"] if row["status"] == "ok"]
    return {row["ring_index"]: row for row in rows
            if bounds[0] <= row["radius_arcsec"] * 3.16e3 / 206264.80624709636 <= bounds[1]}


def differences(first, second, bounds=(2, 4)):
    first, second = usable_rows(first, bounds), usable_rows(second, bounds)
    indices = sorted(first.keys() & second.keys())
    values = [first[key]["circular"]["coefficients_kms"]["c1"] - second[key]["circular"]["coefficients_kms"]["c1"] for key in indices]
    return {"radius_band_kpc": bounds, "radii_arcsec": [first[key]["radius_arcsec"] for key in indices],
            "c1_first_minus_second_kms": values, "mean_difference_kms": float(np.mean(values)),
            "range_difference_kms": [min(values), max(values)]}


def harmonic_summary(dataset):
    rows = list(usable_rows(dataset).values())
    circular = np.array([row["circular"]["coefficients_kms"]["c1"] for row in rows])
    harmonic = [row["harmonic"]["coefficients_kms"] for row in rows]
    change = np.array([row["c1"] for row in harmonic]) - circular
    return {"max_c1_change_when_adding_harmonics_kms": float(np.max(np.abs(change))),
            "c1_change_kms": change, "s1_kms": [row["s1"] for row in harmonic],
            "c3_kms": [row["c3"] for row in harmonic],
            "minimum_occupied_sectors": min(row["occupied_sectors"] for row in rows),
            "scope": "Fourier coefficients at adopted geometry; c1 can itself contain noncircular streaming. Small c1 fitting changes do not prove that c1 equals the gravitational circular speed."}


def pair_comparisons(datasets):
    pairs = [("peak_snr8", "moment1_matched_snr8"), ("peak_snr12", "moment1_matched_snr12"),
             ("theory_matched_snr8", "peak_snr8"), ("theory_matched_snr12", "peak_snr12"),
             ("moment1_robust", "moment1_natural"), ("systemic_low", "moment1_natural"),
             ("systemic_high", "moment1_natural"), ("published_geometry", "moment1_natural")]
    return [{"first": first, "second": second, "inner_2_to_4": differences(datasets[first], datasets[second]),
             "critical_2_to_3": differences(datasets[first], datasets[second], (2, 3))}
            for first, second in pairs]


def main():
    datasets = {row["id"]: row for row in load_json("ring_analysis")["datasets"]}
    spectral = load_json("spectral_profile_check")
    summary = {"comparisons": pair_comparisons(datasets),
               "harmonics": {name: harmonic_summary(datasets[name]) for name in ("moment1_natural", "peak_snr8", "peak_snr12")},
               "prior_residuals": load_json("residual_diagnostics"), "spectral_selection": load_json("cube_peak_summary"),
               "sampling": load_json("sampling_check")["inner_2_to_4_kpc_comparisons"],
               "spectral_profile_check": {key: spectral[key] for key in ("source", "scope", "input_spectra", "matched_accepted_spectra", "ring_comparison")},
               "source_audit": "../data/ngc2403_kinematic_sources.json",
               "scope": json.loads((DATA / "analysis_scope.json").read_text(encoding="utf-8"))}
    save_json(RESULTS / "field_summary.json", summary)
    print(json.dumps({key: row["max_c1_change_when_adding_harmonics_kms"] for key, row in summary["harmonics"].items()}))


if __name__ == "__main__":
    main()
