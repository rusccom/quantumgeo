"""Compare moment and spectral-peak fields on identical sky samples."""
import json

import numpy as np

from gqumond_disk_check.run import save_json
from gqumond_kinematics_check.cube_velocity import peak_map
from gqumond_kinematics_check.map_loader import RESULTS, default_geometry, default_selection, load_map
from gqumond_kinematics_check.ring_fit import analyze_ring
from gqumond_kinematics_check.ring_geometry import prepare_rings
from gqumond_kinematics_check.theory_projection import projected_theory


def analyze_dataset(identifier, sky, options=None):
    options = {} if options is None else options
    geometry = default_geometry() | options.get("geometry", {})
    rings = prepare_rings(sky, default_selection(sky), geometry)
    results = [analyze_ring(ring, geometry, options) for ring in rings]
    print(identifier + ": " + str(sum(row["status"] == "ok" for row in results)) + " usable rings", flush=True)
    return {"id": identifier, "geometry": geometry, "beam": sky["beam"], "stride_pixels": sky["stride_pixels"],
            "estimator": sky.get("estimator", "THINGS intensity-weighted mean"), "rings": results}


def masked_moment(sky, mask_sky):
    velocity = sky["velocity"].copy()
    velocity[~np.isfinite(mask_sky["velocity"])] = np.nan
    return sky | {"velocity": velocity}


def datasets(sky, samples):
    peak8, peak12 = peak_map(sky, samples, 8), peak_map(sky, samples, 12)
    fixed = {"fit_tilt": False}
    return [("moment1_natural", sky, {}), ("moment1_robust", load_map("RO"), fixed),
            ("peak_snr8", peak8, {}), ("moment1_matched_snr8", masked_moment(sky, peak8), fixed),
            ("peak_snr12", peak12, fixed), ("moment1_matched_snr12", masked_moment(sky, peak12), fixed),
            ("theory_matched_snr8", projected_theory(peak8, default_geometry()), fixed),
            ("theory_matched_snr12", projected_theory(peak12, default_geometry()), fixed),
            ("theory_full", projected_theory(sky, default_geometry()), fixed)]


def extra_geometry_cases(sky):
    specifications = [("systemic_low", {"systemic_kms": 131.2}),
                      ("systemic_high", {"systemic_kms": 134.4}),
                      ("published_geometry", {"inclination_deg": 61.8, "pa_deg": 124.1})]
    return [analyze_dataset(name, sky, {"fit_tilt": False, "geometry": geometry})
            for name, geometry in specifications]


def main():
    sky = load_map()
    with np.load(RESULTS / "cube_peak_samples.npz") as saved:
        samples = dict(saved)
    results = [analyze_dataset(*specification) for specification in datasets(sky, samples)]
    results.extend(extra_geometry_cases(sky))
    output = {"datasets": results, "distance_for_angular_labels_mpc": 3.16,
              "geometry_reference": "de Blok2008 Table2 systemic132.8; nominal i63/PA123.7; published alternative Sellwood2021 i61.8/PA124.1",
              "scope": "Descriptive fixed-pixel sector-balanced field analysis; no independent-pixel chi2 or posterior. Circular tilted solutions cannot distinguish warps from streaming. Peak/moment comparisons use identical pixels at each SNR threshold.",
              "theory": "Unchanged final three-galaxy GQUMOND mass model, correctly projected with its fitted i66.4123. No mass or a0 refit to these velocity maps."}
    save_json(RESULTS / "ring_analysis.json", output)
    print(json.dumps({"datasets": len(results)}), flush=True)


if __name__ == "__main__":
    main()
