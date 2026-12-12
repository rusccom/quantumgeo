"""Build the independently imaged source and export it for the gravity solver."""
from ngc2403_source_check.catalogue import download_catalogue
from ngc2403_source_check.download import download
from ngc2403_source_check.geometry import context, load_map
from ngc2403_source_check.photometry import main_measurement, sensitivity_measurements
from ngc2403_source_check.profiles import source_table
from ngc2403_source_check.reporting import calibration, write_json, write_rows, write_table
from ngc2403_source_check.scope import SCOPE


def export_primary(data, primary):
    inclination = data["parameters"]["inclination"]
    table, record = source_table(data, primary["rows"], inclination)
    write_table("source_profiles.csv", table)
    write_rows("measured_harmonics.csv", primary["rows"])
    parameters = data["parameters"] | {"radius_convention": "Exported radius_kpc is physical at the saved distance; d=D/D0 is already applied once. Do not multiply the exported radius by d again."}
    metadata = {"status": "primary_ready", "scope": SCOPE, "parameters": parameters,
                "star_height_kpc": data["data"]["star_height_kpc"] * data["parameters"]["d"],
                "gas_height_kpc": data["data"]["gas_height_kpc"] * data["parameters"]["d"],
                "vertical_law": "sech^2(z/h)/(2h)", "primary_source": record,
                "calibration": calibration(primary["rows"], table, inclination, data["parameters"]["ml"]), "mask": primary["mask"],
                "sky": primary["background"]["record"], "astrometry": primary["astrometry"]}
    write_json("source_metadata.json", metadata)
    print("Primary source ready", record, flush=True)
    return metadata


def export_alternatives(data, variants):
    records = {}
    for label, rows in variants.items():
        if label == "records":
            continue
        angle = 63. if label == "inclination63" else data["parameters"]["inclination"]
        table, record = source_table(data, rows, angle)
        write_table("source_profiles_" + label + ".csv", table)
        write_rows("measured_harmonics_" + label + ".csv", rows)
        records[label] = record
    return records | {"image_sensitivity": variants["records"]}


def run():
    provenance = {"images": download(), "Gaia": download_catalogue()}
    data = context()
    sky = load_map(data)
    primary = main_measurement(sky, data)
    metadata = export_primary(data, primary)
    variants = sensitivity_measurements(sky, data, primary)
    metadata.update({"status": "completed", "provenance": provenance, "alternatives": export_alternatives(data, variants)})
    write_json("source_metadata.json", metadata)


if __name__ == "__main__":
    run()
