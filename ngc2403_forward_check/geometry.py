"""Pre-existing published geometry alternatives for the empirical control only."""
from ngc2403_forward_check.emission import emission_stamps
from ngc2403_forward_check.experiment import refined_control, run_curve, scenario_definitions


def control_geometries(context, latent):
    settings = scenario_definitions()["nominal"]
    variants = {"nominal_63deg": (63., 123.7), "published_61_8deg": (61.8, 124.1)}
    output = {}
    for name, (inclination, pa) in variants.items():
        geometry = context["theory"] | {"inclination_deg": inclination, "pa_deg": pa}
        changed = context | {"theory": geometry}
        stamps = emission_stamps(changed, latent[30]["image"])
        curve = refined_control(changed, stamps, settings)
        summary, _ = run_curve(changed, stamps, curve, settings)
        output[name] = summary | {"curve": curve, "settings": settings,
                                  "scope": "Empirical-control geometry sensitivity only; no gravity model or baryonic reconstruction is changed or evaluated here"}
        print({"geometry_control": name, "max_ring_residual_kms": max(abs(row["model_minus_observed_kms"]) for row in summary["rings"])}, flush=True)
    return output
