"""Observed SPARC photometry/kinematics and THINGS gas profiles."""
from pathlib import Path
import csv
import numpy as np

DATA = Path(__file__).parent / "data"
GALAXIES = ("DDO154", "NGC2403", "NGC3198")
CENTERS = {"DDO154": (193.52375, 27.15275, 229.7),
           "NGC2403": (114.212916667, 65.600805556, 123.7),
           "NGC3198": (154.979166667, 45.549694444, 215.0)}


def table_rows(name):
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    lines = [line for line in lines if line and not line.startswith("#")]
    header = lines[0].split("\t")
    return list(csv.DictReader(lines[3:], fieldnames=header, delimiter="\t"))


def metadata(name):
    lines = (DATA / "SPARC_Lelli2016c.mrt").read_text().splitlines()
    line = next(line for line in lines if line[:11].strip() == name)
    values = [float(line.split()[index]) for index in (2, 5, 11, 13)]
    source = next(row for row in table_rows("leroy2008_sample.tsv")
                  if row["Name"].replace(" ", "") == name)
    return dict(name=name, distance_mpc=values[0], inclination_deg=values[1],
                disk_scale_kpc=values[2], sparc_hi_mass_msun=values[3] * 1e9,
                leroy_distance_mpc=float(source["Dist"]),
                leroy_inclination_deg=float(source["i"]),
                ra_deg=CENTERS[name][0], dec_deg=CENTERS[name][1],
                pa_deg=CENTERS[name][2], star_height_kpc=0.196 * values[2]**0.633)


def read_observations(name):
    lines = (DATA / "SPARC_MassModels_Lelli2016c.mrt").read_text().splitlines()
    rows = [line.split() for line in lines if line[:11].strip() == name]
    values = np.array([[float(item) for item in row[1:]] for row in rows])
    keys = ("distance_mpc", "radius_kpc", "velocity_kms", "error_kms", "gas_kms",
            "disk_kms", "bulge_kms", "disk_lsun_pc2", "bulge_lsun_pc2")
    return dict(zip(keys, values.T))


def read_stars(name, mass_to_light=0.5):
    observed = read_observations(name)
    return dict(radius_kpc=observed["radius_kpc"],
                sigma_msun_pc2=observed["disk_lsun_pc2"] * mass_to_light,
                bulge_lsun_pc2=observed["bulge_lsun_pc2"], mass_to_light=mass_to_light)


def read_leroy(name):
    meta = metadata(name)
    rows = [row for row in table_rows("leroy2008_table7.tsv")
            if row["Name"].replace(" ", "") == name]
    keys = ("r", "SigmaHI", "e_SigmaHI", "SigmaH2", "e_SigmaH2")
    result = {key: np.array([float(row[key]) if row[key].strip() else np.nan
                            for row in rows]) for key in keys}
    result["r"] *= meta["distance_mpc"] / meta["leroy_distance_mpc"]
    factor = np.cos(np.deg2rad(meta["inclination_deg"]))
    factor /= np.cos(np.deg2rad(meta["leroy_inclination_deg"]))
    result.update({key: result[key] * factor for key in keys[1:]})
    result["h2_upper_limit"] = np.isclose(result["SigmaH2"], factor) & ~np.isfinite(result["e_SigmaH2"])
    return result


def read_profiles(name):
    gas = np.genfromtxt(DATA / (name + "_gas.csv"), delimiter=",", names=True)
    return dict(metadata=metadata(name), stars=read_stars(name),
                gas={key: gas[key] for key in gas.dtype.names},
                observations=read_observations(name), leroy=read_leroy(name))
