"""Analytic noise sensitivities and finite reproducibility checks, without p-values."""
import numpy as np

from ngc2403_forward_check.control import sample_weights
from ngc2403_noise_check.model import simulate_noise, whiten


def all_models(model):
    return {"empirical_separable": model} | model["alternatives"]


def probe_weights(context):
    weights = sample_weights(context)
    weights = weights / weights.sum()
    window = np.abs(context["axis"][None, :] - context["observed"][:, None]) < 15.
    base = weights[:, None] * window / window.sum(axis=1)[:, None]
    sign = np.sign(context["observed"] - context["theory"]["systemic_kms"])
    one_channel = np.zeros_like(base)
    one_channel[:, np.argmin(np.abs(context["axis"] - context["theory"]["systemic_kms"]))] = weights
    return {"sky_mean_at_systemic_channel": one_channel, "mean_local_line_window": base,
            "signed_approaching_receding_window": base * sign[:, None]}


def linear_variance(weight, model):
    scaled = weight * model["normalized_std"][:, None]
    covariance_times_weight = model["spatial_covariance"] @ scaled @ model["channel_covariance"].T
    return float(np.sum(scaled * covariance_times_weight))


def analytic_sensitivity(context, model):
    probes, output = probe_weights(context), []
    for label, candidate in all_models(model).items():
        records = {name: {"standard_deviation": np.sqrt(linear_variance(weight, candidate)),
                          "sd_ratio_to_iid": np.sqrt(linear_variance(weight, candidate) / linear_variance(weight, model["alternatives"]["iid"]))}
                   for name, weight in probes.items()}
        output.append({"scenario": label, "linear_probes": records})
    return {"scope": "Conditional variances of illustrative fixed linear combinations in normalized units; not fitted velocity errors or independent evidence", "scenarios": output}


def validate_simulation(context, model):
    output = []
    for name, candidate in all_models(model).items():
        noise = simulate_noise(context, candidate, 240311)
        repeated = simulate_noise(context, candidate, 240311)
        expected = np.random.default_rng(240311).standard_normal(noise.shape)
        white = whiten(noise, candidate)
        difference = float(np.max(np.abs(white - expected)))
        output.append({"scenario": name, "shape": list(noise.shape), "repeated_seed_max_difference": float(np.max(np.abs(noise-repeated))),
                       "whitening_roundtrip_max_error": difference, "roundtrip_pass": difference < 2e-12,
                       "white_mean": float(white.mean()), "white_std": float(white.std())})
    return output


def monte_carlo_probes(context, model, draws=32):
    probes, output = probe_weights(context), []
    for label, candidate in {"empirical_separable": model, "iid": model["alternatives"]["iid"]}.items():
        samples = [simulate_noise(context, candidate, 71000+index) for index in range(draws)]
        measured = {name: float(np.std([np.sum(value*weight) for value in samples], ddof=1)) for name, weight in probes.items()}
        output.append({"scenario": label, "draws": draws, "first_seed": 71000, "empirical_probe_sd": measured,
                       "analytic_probe_sd": {name: np.sqrt(linear_variance(weight, candidate)) for name, weight in probes.items()}})
    return {"scope": "Small fixed-seed Monte Carlo illustration; differences are Monte Carlo noise, not an acceptance threshold", "scenarios": output}
