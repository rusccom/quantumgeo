"""Compact artifacts with explicit conditional, fixed-nuisance interpretation."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gqumond_joint_check.inputs import OUTPUT


def save_json(name, values):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def flat_row(row):
    result = {key: row[key] for key in ("a0_m_s2", "ell_pc", "data_chi2", "conditional_objective", "constant_prior_chi2")}
    result.update({key: row["solar"][key] for key in ("Q2_s2", "quoted_cassini_pull", "solar_chi2")})
    for galaxy in row["galaxies"]:
        for key in ("data_chi2", "max_velocity_change_km_s", "max_velocity_change_over_sigma"):
            result[galaxy["name"] + "_" + key] = galaxy[key]
    return result


def save_table(name, rows):
    table = [flat_row(row) for row in rows]
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def scan_panel(axis, rows):
    positive = [row for row in rows if row["ell_pc"] > 0]
    x = [row["ell_pc"] for row in positive]
    y = [row["a0_m_s2"] / 1e-10 for row in positive]
    colors = np.log10([row["conditional_objective"] for row in positive])
    points = axis.scatter(x, y, c=colors, s=44, cmap="viridis")
    axis.set(xscale="log", xlabel="Shared ell [pc]", ylabel="Shared a0 [1e-10 m/s2]",
             title="log10 conditional objective; fixed nuisance")
    return points


def response_panel(axis, rows, reference):
    selected = [row for row in rows if row["a0_m_s2"] == reference["values"][0] * 1e-10 and row["ell_pc"] > 0]
    for index, saved in enumerate(reference["galaxies"]):
        axis.loglog([row["ell_pc"] for row in selected],
                    [row["galaxies"][index]["max_velocity_change_km_s"] for row in selected], "o-", label=saved["name"])
    axis.set(xlabel="Shared ell [pc]", ylabel="max |Vscreen - VQUMOND| [km/s]",
             title="Galaxy response at saved a0")
    axis.legend(fontsize=8)


def figure(rows, reference):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    points = scan_panel(axes[0], rows)
    fig.colorbar(points, ax=axes[0], label="log10 J")
    response_panel(axes[1], rows, reference)
    fig.suptitle("One action, shared a0 and ell: conditional three-galaxy / Cassini scan")
    fig.savefig(OUTPUT / "conditional_scan.png", dpi=180)
    plt.close(fig)


def summary(result):
    fine = result["validation"]["fine"]
    best = next(row for row in fine if row["label"] == "best")
    reference = next(row for row in fine if row["label"] == "reference_ell_0_1")
    return {"best_fine": flat_row(best), "reference_ell_0_1_fine": flat_row(reference),
            "fine_data_chi2_improvement": reference["data_chi2"] - best["data_chi2"],
            "fine_vs_nominal": result["validation"]["fine_vs_nominal"],
            "domain_vs_nominal": result["validation"]["domain_vs_nominal"],
            "interpretation": result["scope"]["interpretation"]}
