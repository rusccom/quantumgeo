"""Independent local Gaussian/GH-h3 spectral sensitivity on matched pixels."""
import json
import numpy as np
from scipy.optimize import least_squares
from gqumond_disk_check.run import save_json
from gqumond_kinematics_check.cube_velocity import noise_estimates, read_spectra
from gqumond_kinematics_check.map_loader import RESULTS, default_geometry, default_selection, load_map
from gqumond_kinematics_check.ring_fit import analyze_ring
from gqumond_kinematics_check.ring_geometry import disk_coordinates, prepare_rings
from gqumond_kinematics_check.theory_projection import projected_theory

SOURCE = "https://wwwmpa.mpa-garching.mpg.de/GASS/Bluedisk/docs/gausshermite.pdf"


def hermite_shape(w, h3):
    return np.exp(-0.5 * w**2) * (1 + h3 * (2 * w**3 - 3 * w) / np.sqrt(3))


def line_profile(parameters, velocity, hermite):
    amplitude, center, width, background = parameters[:4]
    h3 = parameters[4] if hermite else 0.
    return amplitude * hermite_shape((velocity - center) / width, h3) + background


def residual(parameters, data, hermite):
    velocity, signal = data
    return line_profile(parameters, velocity, hermite) - signal


def peak_offset(h3):
    if abs(h3) < 1e-12:
        return 0.
    coefficient = h3 / np.sqrt(3)
    roots = np.roots([-2 * coefficient, 0, 9 * coefficient, -1, -3 * coefficient])
    real = roots.real[np.abs(roots.imag) < 1e-9]
    return float(real[np.argmax(hermite_shape(real, h3))])


def fit_line(data, initial, hermite):
    peak, amplitude, channel = initial
    start = [amplitude, peak, 10., 0.]
    lower, upper = [0.1, peak - 15, channel, -3], [5 * amplitude, peak + 15, 30., 3.]
    if hermite:
        start, lower, upper = start + [0.], lower + [-0.3], upper + [0.3]
    fit = least_squares(residual, start, args=(data, hermite), bounds=(lower, upper),
                        x_scale="jac", max_nfev=120, ftol=1e-7, xtol=1e-7, gtol=1e-7)
    h3 = fit.x[4] if hermite else 0.
    peak = fit.x[1] + fit.x[2] * peak_offset(h3)
    return {"parameters": fit.x, "peak": peak, "success": fit.success,
            "active_bounds": fit.active_mask,
            "bound_hit": bool(np.any(fit.active_mask)), "rms_noise_units": float(np.sqrt(np.mean(fit.fun**2))),
            "minimum_shape_over_amplitude": float(np.min(hermite_shape(np.linspace(-5, 5, 1001), h3)))}


def selected_sky(sky, samples):
    radius = disk_coordinates(sky, default_geometry())["radius"] * 3.16e3 / 206264.80624709636
    indices = samples["sample_indices"]
    good = samples["valid"] & (samples["snr"] >= 8) & (radius[indices] >= 2) & (radius[indices] <= 4)
    velocity = np.full_like(sky["velocity"], np.nan)
    velocity[indices[good]] = sky["velocity"][indices[good]]
    peaks = np.full_like(velocity, np.nan)
    peaks[indices[good]] = samples["peak_velocity_kms"][good]
    return sky | {"velocity": velocity}, peaks


def fitted_samples(sky, peaks):
    indices, spectra, axis = read_spectra(sky)
    baseline, noise = noise_estimates(spectra, axis, sky["velocity"][indices])
    gaussian, hermite = [], []
    channel = float(np.median(np.abs(np.diff(axis))))
    for row, index in enumerate(indices):
        keep = np.abs(axis - peaks[index]) <= 40
        data = (axis[keep], (spectra[row, keep] - baseline[row]) / noise[row])
        initial = (peaks[index], float(np.max(data[1])), channel)
        gaussian.append(fit_line(data, initial, False))
        hermite.append(fit_line(data, initial, True))
    return indices, gaussian, hermite


def packed_fits(records):
    return {key: np.array([record[key] for record in records]) for key in records[0]}


def acceptance(gaussian, hermite):
    valid = np.ones(len(hermite["peak"]), dtype=bool)
    for fitted in (gaussian, hermite):
        valid &= fitted["success"] & ~fitted["bound_hit"] & (fitted["rms_noise_units"] <= 2.5)
    return valid & np.isfinite(hermite["peak"]) & np.isfinite(gaussian["peak"])


def matched_map(sky, indices, values, accepted):
    velocity = np.full_like(sky["velocity"], np.nan)
    velocity[indices[accepted]] = np.asarray(values)[accepted]
    return sky | {"velocity": velocity}


def analyze_field(sky):
    geometry = default_geometry()
    rings = prepare_rings(sky, default_selection(sky), geometry)
    records = [analyze_ring(ring, geometry, {"fit_tilt": False}) for ring in rings]
    return [record for record in records if record["status"] == "ok"]


def matched_fields(sky, indices, peaks, fitted):
    gaussian, hermite, accepted = fitted
    fields = {"moment1": sky["velocity"][indices], "parabolic": peaks[indices],
              "gaussian_peak": gaussian["peak"], "experimental_gh3_peak": hermite["peak"]}
    maps = {key: matched_map(sky, indices, values, accepted) for key, values in fields.items()}
    maps["gqumond_theory"] = projected_theory(maps["experimental_gh3_peak"], default_geometry())
    return {key: analyze_field(value) for key, value in maps.items()}


def fit_quality(fitted):
    return {"successful": int(np.sum(fitted["success"])), "bound_hits": int(np.sum(fitted["bound_hit"])),
            "bound_hits_by_parameter_amplitude_mu_sigma_background_h3": np.sum(fitted["active_bounds"] != 0, axis=0).tolist(),
            "rms_noise_units_quantiles": np.quantile(fitted["rms_noise_units"], [.1, .5, .9]).tolist(),
            "negative_wing_below_minus_005_fraction": float(np.mean(fitted["minimum_shape_over_amplitude"] < -0.05)),
            "note": "Residual/noise ratios describe fit quality; the measured noise, selection and model adequacy have not been calibrated into a chi-square probability"}


def ring_comparison(fields):
    maps = {key: {row["ring_index"]: row for row in rows} for key, rows in fields.items()}
    common = sorted(set.intersection(*(set(rows) for rows in maps.values())))
    result = []
    for index in common:
        row = maps["experimental_gh3_peak"][index]
        c1 = {key: rows[index]["circular"]["coefficients_kms"]["c1"] for key, rows in maps.items()}
        result.append({"radius_kpc": row["radius_arcsec"] * 3.16e3 / 206264.80624709636,
                       "pixels": row["pixel_count"], "c1_kms": c1,
                       "gh3_minus_parabolic_kms": c1["experimental_gh3_peak"] - c1["parabolic"],
                       "theory_minus_gh3_kms": c1["gqumond_theory"] - c1["experimental_gh3_peak"]})
    return result


def save_samples(indices, peaks, fitted):
    gaussian, hermite, accepted = fitted
    arrays = {"sample_indices": indices, "parabolic_peak_kms": peaks[indices], "accepted": accepted}
    arrays.update({"gaussian_" + key: values for key, values in gaussian.items()})
    arrays.update({"gh3_" + key: values for key, values in hermite.items()})
    np.savez_compressed(RESULTS / "spectral_profile_check.npz", **arrays)


def main():
    sky = load_map()
    samples = dict(np.load(RESULTS / "cube_peak_samples.npz"))
    subset, peaks = selected_sky(sky, samples)
    indices, first, second = fitted_samples(subset, peaks)
    gaussian, hermite = packed_fits(first), packed_fits(second)
    accepted = acceptance(gaussian, hermite)
    fitted = gaussian, hermite, accepted
    fields = matched_fields(sky, indices, peaks, fitted)
    result = {"source": SOURCE, "formula": "A exp(-w^2/2) [1+h3(2w^3-3w)/sqrt(3)]+B, w=(v-mu)/sigma; h4=0",
              "scope": "Independent experimental GH-h3 and Gaussian sensitivity, not the official THINGS Hermite field; nominal 2-4kpc, initial parabolic SNR>=8; no gravity refit. Truncated GH can have negative far wings and is a local line-shape approximation, not a globally positive emission model",
              "fit_convention": "Optical heliocentric velocity axis; +/-40km/s about initial parabolic peak; sigma[channel_spacing,30], mu within15km/s, h3[-.3,.3], background within3 measured noise; peak from stationary roots, not mu",
              "acceptance": "Both estimators converge without an active bound and have RMS residual/noise<=2.5; descriptive quality cut, not a confidence level",
              "input_spectra": len(indices), "matched_accepted_spectra": int(np.sum(accepted)),
              "accepted_gh3_negative_wing_fraction_below_minus_005": float(np.mean(hermite["minimum_shape_over_amplitude"][accepted] < -0.05)),
              "gaussian_quality": fit_quality(gaussian), "gh3_quality": fit_quality(hermite),
              "ring_comparison": ring_comparison(fields), "fields": fields}
    save_samples(indices, peaks, fitted)
    save_json(RESULTS / "spectral_profile_check.json", result)
    print(json.dumps({key: result[key] for key in ("input_spectra", "matched_accepted_spectra", "gaussian_quality", "gh3_quality", "ring_comparison")}), flush=True)


if __name__ == "__main__":
    main()
