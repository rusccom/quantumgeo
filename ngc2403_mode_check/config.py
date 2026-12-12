"""Declared controls for boundary dependence and stationary feedback modes."""
from pathlib import Path

from ngc2403_response_check.config import BASE

OUTPUT = Path(__file__).parent / "results"
STRENGTH = .005
CASES = {"expanded": BASE | {"inner_kpc": .35, "outer_kpc": 16.},
         "contracted": BASE | {"inner_kpc": .7, "outer_kpc": 10.},
         "pattern3": BASE | {"pattern_kms_kpc": 3.},
         "pattern6": BASE | {"pattern_kms_kpc": 6.}}
GRIDS = {"primary": {"radial_count": 1801, "max_degree": 512, "angular_count": 768},
         "angular": {"radial_count": 1801, "max_degree": 768, "angular_count": 1024},
         "bvp": {"radial_count": 1801, "max_degree": 512, "angular_count": 768},
         "radial": {"radial_count": 3001, "max_degree": 512, "angular_count": 768}}
SCOPE = {"purpose": "Separate finite-annulus boundary sensitivity, stationary feedback modes and observational pattern-speed constraints before nonlinear evolution.",
         "source_strength": "0.005 of the measured stellar m2, an artificial linear method control; not a galaxy fit.",
         "boundaries": "S=0 at the two stated edges. These are mathematical controls, not independently measured or outgoing galactic boundaries.",
         "pattern_controls": "Omega_p=0,3,6 km/s/kpc are numerical controls. Published faster spiral-pattern estimates may place corotation inside the annulus and are checked separately.",
         "modes": "Eigenvalues of the stationary feedback K=LJ do not measure temporal growth rates.",
         "scope": "Same calibrated radial mass, prescribed vertical heights, midplane fluid closure and verified analytic GQUMOND derivative as the preceding stage.",
         "context7": "Unavailable in tool inventory; official SciPy documentation consulted."}
