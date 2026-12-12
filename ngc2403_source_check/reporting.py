"""Portable mass-source interface and honest photometric diagnostics."""
import csv
import json

import numpy as np

from ngc2403_source_check.geometry import OUTPUT


def write_json(name, data):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_rows(name, rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(name, table):
    rows = [{key: values[index] for key, values in table.items()} for index in range(len(table["radius_kpc"]))]
    write_rows(name, rows)


def calibration(rows, table, inclination, mass_to_light):
    zero_point = -2.5 * np.log10(1e6 / 206264.80624709636**2 / 280.9)
    conversion = 10**(-.4 * (zero_point - 3.24 - 21.572)) * np.cos(np.deg2rad(inclination))
    selected = [row for row in rows if 1 <= row["radius_kpc"] <= 6]
    mass = np.interp([row["radius_kpc"] for row in selected], table["radius_kpc"], table["star_surface0_msun_pc2"])
    intensity = np.array([row["intensity0_MJy_sr"] for row in selected])
    ratio = conversion * intensity * mass_to_light / mass
    return {"IRAC1_Vega_zero_point_Jy": 280.9, "solar_absolute_magnitude_3p6": 3.24,
            "faceon_lsun_pc2_per_MJy_sr": float(conversion), "map_mass_over_chosen_mass_quantiles_r1to6": np.quantile(ratio, [.05, .5, .95]).tolist(),
            "with_091_extended_source_factor_quantiles": np.quantile(.91*ratio, [.05, .5, .95]).tolist(),
            "scope": "Calibration cross-check only; main mass normalization is the explicitly declared SPARC source. Neither calibration choice changes the measured fractional m2."}
