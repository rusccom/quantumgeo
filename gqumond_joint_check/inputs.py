"""Fixed action, nuisance values and numerical grids for the conditional scan."""
import hashlib
import json
from pathlib import Path

from gqumond_disk_check.scans import default_settings
from gqumond_screening_check.parameters import load_parameters

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results"
REFERENCE = ROOT / "gqumond_disk_check/results/nuisance_fit.json"


def inputs():
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["final"]
    return {"reference": reference, "solar": load_parameters()}


def grids():
    base = default_settings()
    return {"coarse": base | {"radial_count": 801, "max_degree": 256, "angular_count": 512},
            "nominal": base,
            "fine": base | {"radial_count": 2401, "max_degree": 1024, "angular_count": 1536},
            "domain": base | {"r_min": 1e-8, "r_max": 2000., "radial_count": 1921}}


def scope():
    return {"action": "P=(p.p/D)Q(D/a0^2); D=p.p+ell^2 H:H; nu=nu2; f=u/(1+u); Q(0)=0",
            "parameters": "One shared a0 and physical ell; all 12 nuisance parameters fixed at saved final values.",
            "objective": "sum(galaxy diagonal-error residual^2)+Cassini quoted pull^2; constant nuisance penalty reported separately.",
            "solar": "Point Sun and uniform Newtonian external field; nominal physical ge=2.32e-10 m/s^2, scalar nu2 mapping.",
            "solar_sensitivity": "ge=2.00,2.48e-10; thin-disk mapping at Sigma=47 Msun/pc^2; no joint Galactic solution.",
            "large_length_warning": "At kpc-scale ell Galactic curvature can enter the Hessian invariant; uniform-field solar predictions are exploratory conditional values.",
            "galaxies": "Three isolated axisymmetric disks with fixed reconstructed profiles and heights; no galactic EFE, covariance or raw kinematic refit.",
            "scaling": "Physical ell in pc converted to nominal-grid kpc as ell/(1000*d); V multiplied by sqrt(d)*sin(i)/sin(i0).",
            "interpretation": "Conditional scan and local numerical minimization, not a full nuisance refit, posterior, p-value or model-independent exclusion.",
            "optimization_grid": "Local minimization uses the coarse grid; nominal/fine/domain outputs reevaluate fixed candidates without claiming a refined-grid optimum.",
            "numerics": "Direct Newtonian jet reused; exact action tensor term; ell=0 baseline reused per a0; nonpositive observed radial forces rejected.",
            "validation_target": "max velocity difference / tabulated sigma <0.1; unresolved grids explicitly flagged."}


def hashes():
    paths = [REFERENCE, ROOT / "gqumond_screening_check/data/model.json"]
    paths += list((ROOT / "gqumond_disk_check/data").glob("*"))
    paths += [ROOT / "qumond_efe_check/data/sources.json", ROOT / "solar_system_check/data/orbits.json"]
    features = ["gqumond_joint_check", "gqumond_disk_check", "gqumond_screening_check",
                "qumond_efe_check", "solar_system_check"]
    paths += [path for feature in features for path in (ROOT / feature).glob("*.py")]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths if path.is_file()}
