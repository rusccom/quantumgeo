"""Spatial-resolution sensitivity of the two full harmonic models."""
import numpy as np

from ngc2403_forward_check.diagnostics import ring_values
from ngc2403_forward_check.emission import emission_stamps
from ngc2403_flow_check.basis import line_field
from ngc2403_flow_check.experiment import evaluate_field


def spatial_check(context, latent, models, arrays):
    stamps = emission_stamps(context, latent, 2)
    output = {}
    for name in ("fixed_harmonic", "harmonic_control"):
        item = models[name]
        centers = line_field(context, stamps, item["specification"], item["solution"])
        predicted = evaluate_field(context, stamps, centers)["gaussian"]
        coarse = arrays[name + "_in_sample_kms"]
        first, second = ring_values(context, coarse), ring_values(context, predicted)
        change = max(abs(first[key]["c1_kms"] - second[key]["c1_kms"]) for key in first)
        output[name] = {"comparison": "1pixel to0.5pixel quadrature, same fitted coefficients",
                        "max_sample_difference_kms": float(np.max(np.abs(coarse - predicted))),
                        "max_ring_c1_difference_kms": change, "within_0_05_kms_ring_target": change < .05}
        print({"quadrature": name, "max_ring_change_kms": change}, flush=True)
    return output
