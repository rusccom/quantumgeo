"""Source sampling, regularization and photometric-sensitivity diagnostics."""
import hashlib
import json

import numpy as np

from gqumond_disk_check.density_profile import profile_mass, radial_profile
from ngc2403_source_check.geometry import OUTPUT, context, load_map
from ngc2403_source_check.photometry import main_measurement
from ngc2403_source_check.profiles import source_table
from ngc2403_source_check.reporting import write_json, write_rows, write_table


def read_table(name):
    values = np.genfromtxt(OUTPUT / name, delimiter=",", names=True)
    return {key: values[key] for key in values.dtype.names}


def compare(reference, candidate):
    keep = (reference["radius_kpc"] >= 2) & (reference["radius_kpc"] <= 4)
    ratio = lambda table: (table["star_surface2_real_msun_pc2"] + 1j*table["star_surface2_imag_msun_pc2"]) / table["star_surface0_msun_pc2"]
    first, second = ratio(reference)[keep], ratio(candidate)[keep]
    phase = .5 * np.angle(second / first) * 180 / np.pi
    return {"core_r2to4_complex_fraction_change_rms": float(np.sqrt(np.mean(abs(second-first)**2))),
            "core_r2to4_complex_fraction_change_max": float(np.max(abs(second-first))),
            "core_r2to4_phase_change_max_deg": float(np.max(abs(phase))),
            "core_r2to4_fraction_amplitude_quantiles": np.quantile(abs(second), [0, .5, 1]).tolist()}


def sampling_and_smoothing(data, reference):
    sky = load_map(data, stride=1)
    primary = main_measurement(sky, data)
    native, record = source_table(data, primary["rows"], data["parameters"]["inclination"])
    write_table("source_profiles_native_sampling.csv", native)
    write_rows("measured_harmonics_native_sampling.csv", primary["rows"])
    rows = list(np.genfromtxt(OUTPUT / "measured_harmonics.csv", delimiter=",", names=True))
    rows = [{key: row[key] for key in row.dtype.names} for row in rows]
    result = {"native_sampling": compare(reference, native) | {"regularization": record["m2_choice"]}}
    for width in (.2, .4):
        changed, record = source_table(data, rows, data["parameters"]["inclination"], width)
        write_table("source_profiles_smoothing" + str(width) + ".csv", changed)
        result["smoothing" + str(width)] = compare(reference, changed) | {"regularization": record["m2_choice"]}
    return result


def evidence(reference, metadata):
    radius = reference["radius_kpc"]
    mass = lambda column: float(2*np.pi*1e6*np.trapezoid(radius*reference[column], radius))
    raw = np.genfromtxt(OUTPUT / "measured_harmonics.csv", delimiter=",", names=True)
    core = raw[(raw["radius_kpc"] >= 2) & (raw["radius_kpc"] <= 4)]
    scatter = np.hypot(core["jackknife_I2_real_scatter"], core["jackknife_I2_imag_scatter"]) / core["intensity0_MJy_sr"]
    full = lambda column: profile_mass(radial_profile(radius, reference[column])) * 1e6
    return {"star_mass_export_over_prior_total": mass("star_surface0_msun_pc2") / metadata["primary_source"]["star_mass_msun"],
            "gas_mass_export_over_prior_total": mass("gas_surface0_msun_pc2") / metadata["primary_source"]["gas_mass_msun"],
            "star_mass_with_solver_exponential_tail_over_prior_total": full("star_surface0_msun_pc2") / metadata["primary_source"]["star_mass_msun"],
            "gas_mass_with_solver_exponential_tail_over_prior_total": full("gas_surface0_msun_pc2") / metadata["primary_source"]["gas_mass_msun"],
            "tail_scope": "The table ends at30 physical kpc; gravity uses the existing positive log spline and terminal exponential monopole tail. Stellar m2 has already tapered to zero at8.5 kpc and must not receive another taper.",
            "max_harmonic_design_condition_core": float(core["design_condition"].max()),
            "sector_jackknife_complex_fraction_scatter_core_quantiles": np.quantile(scatter, [0,.5,1]).tolist(),
            "uncertainty_scope": "Jackknife and alternatives are descriptive structure/masking/sampling sensitivity; no formal total error or independently measured stellar mass is claimed."}


def run():
    reference = read_table("source_profiles.csv")
    metadata = json.loads((OUTPUT / "source_metadata.json").read_text())
    record = evidence(reference, metadata)
    record["primary_csv_sha256"] = hashlib.sha256((OUTPUT / "source_profiles.csv").read_bytes()).hexdigest()
    record["alternatives"] = {label: compare(reference, read_table("source_profiles_" + label + ".csv"))
                              for label in ("larger_foreground_mask", "sky_plane", "dust_bright_veto", "inclination63")}
    record["numerical"] = sampling_and_smoothing(context(), reference)
    write_json("validation.json", record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    run()
