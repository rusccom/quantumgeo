"""Fixed physical controls and validity criteria for the source-response stage."""
from pathlib import Path

OUTPUT = Path(__file__).parent / "results"
BASE = {"inner_kpc": .5, "outer_kpc": 12., "sound_kms": 10., "pattern_kms_kpc": 0.,
        "mode": 2, "boundary": "density", "nodes": 801, "tolerance": 1e-6}
GRAVITY_GRID = {"radial_count": 1801, "max_degree": 192, "angular_count": 384, "azimuth_count": 16}
CRITERIA = {"max_density_fraction": .3, "max_velocity_fraction": .2,
            "max_nonlinear_force_fraction": .1, "max_m4_to_m2_force": .05,
            "max_nonlinear_continuity_fraction": .1,
            "max_boundary_velocity_change_kms": 1., "feedback_relative_tolerance": .002,
            "feedback_iterations": 16, "feedback_relaxation": .4}
SCOPE = {
    "chain": "Independent IRAC stellar morphology and fixed radial mass calibration -> one GQUMOND action for all potential modes -> isothermal Euler/continuity response -> predicted HI density and spectra.",
    "gas": "Two-dimensional atomic HI+He surface fluid with constant effective sound speed. Gravity and emission use the same prescribed sech² vertical source profile; planar dynamics use the midplane force and height-independent velocities. This closure does not solve vertical hydrostatic equilibrium. Molecular gas contributes a fixed monopole. Pressure-supported equilibrium uses Omega²=(Phi0'+cs² dlnSigma0/dR)/R.",
    "linear_response": "Re[(U,V,S) exp(im(theta-Omega_p*t))], W=Phi_m+cs²S. Both Euler components and continuity are solved simultaneously. The first-order W,U system has no division by kappa²-omega². Corotation omega=m(Omega-Omega_p)=0 is excluded across the entire domain.",
    "coordinates": "Physical kpc at the saved distance. NE-positive far side: X=east*sin(PA)+north*cos(PA); Y=(-east*cos(PA)+north*sin(PA))/cos(i). LOS=Vsys+sin(i)*(vphi*cos(theta)+vR*sin(theta)). Complex amplitudes mean Re[A exp(im theta)].",
    "boundaries": "Finite-annulus controls: S=0 at both edges (primary), U=0 at both edges (sensitivity). These are not asserted as measured galactic boundaries or outgoing-wave conditions. Domain changes expose the unknown wave response. No clipping at Lindblad turning points or artificial damping.",
    "feedback": "The first response freezes gas perturbation gravity (Cowling). The coupled calculation directly solves (I-LJ)S=b, with J the verified analytic GQUMOND action derivative about the axisymmetric source. Atomic Sigma0*S is confined to the annulus with S=0 edges. Angular, radial and feedback-density grid checks are separate from algebraic residuals. Full-action forces and density closure are checked separately; this is a finite-annulus linear closure, not a global nonlinear gas simulation. The failed relaxed iteration remains only a diagnostic.",
    "emission": "The predicted positive atomic Sigma0*(1+Re[S exp(2i theta)]) supplies the brightness, integrated through the same prescribed sech² height as the gravitational source. Beyond the finite fluid annulus, retain the axisymmetric density/pressure-supported velocity and set U,V,S to zero; report the exterior flux fraction and possible boundary velocity discontinuity. No fluid spline extrapolation. Convolve once with beam and channels, retain physical HI conversion without per-ray amplitude rescaling. One global flux factor is diagnostic only.",
    "comparison": "Same 783 selected spectra; fixed parameter comparisons are conditional predictions, not independent gravity validation. Velocity and density morphology are compared separately. No new selection, rotation-curve chi2 or significance claim. Coarse coupled spectra that failed refinement are retained only as illustrations, never as validated predictions.",
    "validity": "Density positivity, small linear perturbations, exact linear-equation residuals, nonlinear remainder, potential m4, resolution and boundary changes are retained as separate gates. Numerical convergence does not establish physical validity.",
    "parameters": "Saved mass/distance/geometry/a0 and ell0.1pc are reference inputs. Stellar m2 scale and sound/pattern/boundary changes are stated sensitivities, not measured confidence intervals or tuned velocity harmonics.",
    "context7": "Context7 tools unavailable; official SciPy documentation consulted.",
    "sources": ["https://arxiv.org/html/astro-ph/0510069", "https://arxiv.org/html/2305.01589",
                "https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_bvp.html"]}


def scenario_settings():
    return {"primary": dict(BASE), "velocity_edges": BASE | {"boundary": "velocity"},
            "expanded_domain": BASE | {"inner_kpc": .35, "outer_kpc": 16.},
            "contracted_domain": BASE | {"inner_kpc": .7, "outer_kpc": 10.},
            "sound8": BASE | {"sound_kms": 8.}, "sound12": BASE | {"sound_kms": 12.},
            "pattern3": BASE | {"pattern_kms_kpc": 3.}, "pattern6": BASE | {"pattern_kms_kpc": 6.}}
