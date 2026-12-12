"""Inventory existing geometry information without double-counting velocity data."""
import json

from ngc2403_forward_check.inputs import ROOT


def geometry_inventory(result):
    nuisance_path = ROOT / "gqumond_disk_check/data/nuisance_sources.json"
    audit_path = ROOT / "gqumond_kinematics_check/data/ngc2403_kinematic_sources.json"
    nuisance = json.loads(nuisance_path.read_text(encoding="utf-8"))["galaxies"]["NGC2403"]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    published = audit["published_geometry"]
    rows = [{"source": "SPARC", "inclination_deg": nuisance["inclination_deg"],
             "quoted_error_deg": nuisance["inclination_sigma_deg"], "origin": "Catalogue adopted kinematic geometry"},
            {"source": "Fr02", "inclination_deg": published["Fr02"]["mean_inclination_deg"],
             "quoted_error_deg": published["Fr02"]["inclination_quoted_error_deg"], "origin": "HI tilted rings, outer geometry average"},
            {"source": "Da06", "inclination_deg": published["Da06"]["kinematic_inclination_deg"],
             "quoted_error_deg": published["Da06"]["inclination_quoted_error_deg"], "origin": "Halpha kinematics"},
            {"source": "Se21", "inclination_deg": published["Se21"]["inclination_deg"],
             "quoted_error_deg": published["Se21"]["inclination_bootstrap_error_deg"], "origin": "HI h3 map with global geometry/bootstrap"}]
    return {"existing_measurements": rows, "source_urls": audit["sources"],
            "toy_geometry_sensitivity": result["geometry_requirements"],
            "interpretation": "Different tracers, reductions, radial domains and quoted error definitions. Do not combine these entries as independent Gaussian priors, and do not replace their errors by the toy sensitivity threshold. Kinematic geometry reuses velocity information; independent morphology also requires explicit intrinsic-shape/thickness assumptions. Source-constrained gravity and gas dynamics may break the toy degeneracy without achieving the toy inclination precision."}
