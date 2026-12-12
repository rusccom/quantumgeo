"""Prespecified experiment and its scientific boundaries."""
from pathlib import Path

OUTPUT = Path(__file__).parent / "results"
SETTINGS = {"reference_radius_kpc": 3., "reference_monopole_speed_kms": 110.,
            "source_sx_kpc": 3., "sound_speed_kms": 10., "potential_difference_kms": 5.,
            "noise_seeds": list(range(240300, 240324)), "iid_fit_seeds": 8}
PLAN = [
    {"step": 1, "action": "Specify an exact isothermal Euler/continuity solution and its inverse problem",
     "criterion": "Positive density and restoring potential; independently verified equation residuals"},
    {"step": 2, "action": "Measure released-cube noise and construct an explicit positive covariance approximation",
     "criterion": "Retain masks, pair support, empirical discrepancies and alternative noise models"},
    {"step": 3, "action": "Inject analytic brightness and velocities through the actual sky positions, beam and channels",
     "criterion": "Independent spatial quadrature agrees; conditional known-geometry recovery is calibrated"},
    {"step": 4, "action": "Vary inclination and intrinsic density shape together while enforcing fluid equations",
     "criterion": "Quantify potential separation, spectral distance, inverse rank and external geometry precision"},
    {"step": 5, "action": "Check necessary dynamical conditions for the previously fitted real-galaxy flows",
     "criterion": "Separate failure of a stationary flow interpretation from exclusion of a gravity theory"},
    {"step": 6, "action": "Choose the next inference stage using identifiability results",
     "criterion": "Do not start an unconstrained joint gravity fit if allowed configurations are observationally identical"}]
SCOPE = {
    "purpose": "Determine whether a fully specified fluid-dynamical inverse problem is identifiable under known versus unknown geometry.",
    "model": "Exact stationary two-dimensional isothermal, non-self-gravitating tracer: vx=-a*y, vy=b*x; Sigma=Sigma0 exp[-x²/(2sx²)-y²/(2sy²)]; b=a sy²/sx²; P=cs²Sigma. External Phi=.5[(ab+cs²/sx²)x²+(ab+cs²/sy²)y²].",
    "physical_limit": "The harmonic external potential is a local analytic control, not a finite-mass galaxy, not a flat rotation curve and not a self-consistent GQUMOND mass solution. Isotropic line dispersion is assumed equal to the effective isothermal sound speed. Finite-thickness dynamics, shocks, pattern evolution and gas self-gravity are absent.",
    "velocity_definition": "Vmono(R)=R sqrt(ab+.5cs²(1/sx²+1/sy²)) is the circular speed of the azimuthally averaged potential, not an actual circular orbit in an anisotropic potential.",
    "brightness": "The analytic Gaussian density supplies the emission. Projected I0=Sigma0/cos(i), sky scale B=sy*cos(i). One global brightness normalization gives the observed median peak SNR; no per-ray amplitude normalization. Real MOM0 is not substituted into this solution.",
    "observation": "Use the actual783 positions, saved physical distance, PA and restoring beam, and all61 velocity channels. Gaussian brightness times a Gaussian beam is integrated analytically; channel averages use exact Gaussian integrals. Independent native and half-pixel beam quadrature uses the shared mixture implementation.",
    "noise": "Empirically motivated separable positive covariance from the released cube, with explicit sensitivity models. Its Gaussian realizations define this conditional experiment; this is not a calibrated likelihood for the real galaxy.",
    "inverse": "Fit six observable combinations: projected brightness amplitude/scales, LOS velocity gradient, line dispersion and systemic speed. Fixed inclination converts them to potential coefficients. Unknown inclination adds one exactly unobservable physical direction.",
    "degeneracy": "For fixed I0,sx,B,K,cs: sy=B/cos(i), b=K/sin(i), a=b*sx²/sy², Sigma0=I0*cos(i). All projected brightness and velocity profiles are identical while the potential changes. Dynamics alone does not remove this geometry/shape degeneracy.",
    "selection": "The existing real-data selection determines positions only. Synthetic spectra are not reselected by SNR, fitted width or residual; synthetic failures are retained. Noisy recovery uses all channels directly, not truth-initialized peak extraction.",
    "statistics": "24 prespecified Gaussian noise realizations; Jacobian uncertainties are conditional on the chosen analytic family and covariance. This small ensemble is a diagnostic, not precise frequentist coverage or a galaxy confidence interval. The first8 also use an incorrect iid likelihood as a sensitivity.",
    "decision_limit": "An exact counterexample refutes unconditional identifiability for this analytic class. It does not prove NGC2403 or GQUMOND unidentifiable after independent geometry and source-density constraints.",
    "context7": "No Context7 tools available; official SciPy documentation used.",
    "sources": ["https://arxiv.org/html/astro-ph/0703688", "https://arxiv.org/html/astro-ph/0510069",
                "https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html"]}
