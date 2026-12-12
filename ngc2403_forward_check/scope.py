"""Fixed scope and numerical criteria for the conditional forward experiment."""
SCOPE = {
    "question": "Can finite beam and channel response explain the sign-changing 2-4 kpc NGC2403 mismatch for the saved fixed mass model?",
    "theory": "Saved final GQUMOND, a0=1.719888861278138e-10 m/s2, ell=0.1 pc; fixed mass/distance/inclination. A dense stellar-shape sensitivity uses the same parameters.",
    "geometry": "Saved inclination 66.41225843492695 deg, PA123.7, Vsys132.8 km/s, fixed center; radial coordinates refer to nominal D0=3.16Mpc, with saved projected amplitudes preserving physical distance scaling.",
    "emission": "Optically thin single Gaussian per intrinsic sky position; circular infinitesimally thin disk; spatially constant intrinsic sigma=6,10,16 km/s. No lagging thick component, warp, spiral flow, opacity or multiple phases.",
    "brightness": "Positive latent 2D brightness reconstructed from MOM0 by 10/30 Richardson-Lucy iterations with recorded elliptical Gaussian beam and a valid-pixel normalization. Observed MOM0 is not used directly as an intrinsic image. Early stopping is a conditional regularization scenario, not a unique deconvolution or an uncertainty interval.",
    "beam": "Restoring Gaussian read from FITS HISTORY, evaluated using celestial WCS pixel directions; one spatial convolution. Five-sigma half-width; 1 and0.5pixel spatial quadrature. No model of interferometric missing modes/CLEAN residuals.",
    "spectral": "Full FELO-HEL optical heliocentric WCS, exact Gaussian integrals between velocity-channel midpoints. A top-hat channel is an approximation to the instrumental response; an additional [1/4,1/2,1/4] smoothing is sensitivity only, not a claim about the historical correlator response.",
    "amplitude": "Each synthetic spectrum is normalized to the observed Gaussian amplitude; this isolates centroid bias. This is a selected-spectrum forward experiment, not a flux-calibrated full-cube likelihood.",
    "selection": "The same783 positions accepted by the existing Gaussian/GH3 comparison; no model-dependent reselection. Original Gaussian estimator, +/-40km/s about each spectrum's own parabolic peak and original fit bounds. The synthetic peak search uses its own intensity-weighted mean, analogous to the observed moment-one reference. Noiseless synthetic spectra; noise-driven selection bias is not marginalized.",
    "control": "Eight knots span the centers of the actual accepted sightlines, with constant amplitude continuation outside; positive piecewise-linear circular amplitudes fitted to the same Gaussian velocities and geometry, first using beam centroids then up to3 Gaussian-estimator corrections. Weakly supported beam-tail radii do not set free knots. In-sample procedural control, not independent validation or a dark-halo model.",
    "statistics": "Nominal20arcsec rings and24 azimuth sectors, equal total weight per occupied sector. RMS and residuals are descriptive; no independent-pixel chi2, p-value or theory-wide exclusion.",
    "geometry_control": "After the fixed-geometry control exceeded the descriptive ring threshold, the two geometry alternatives already specified in the old analysis_scope were checked: i63/PA123.7 and i61.8/PA124.1. Only empirical controls change geometry; the gravity model is not silently reprojected as a self-consistent new mass model.",
    "criteria": {"max_quadrature_ring_difference_kms": 0.05,
                 "max_control_ring_residual_kms": 0.5,
                 "interpretation": "Descriptive thresholds, not confidence thresholds. Follow-up audit established that the ring threshold is not a universal validity gate: a converged continuous curve and a separate top-hat ring compression have different normal equations. control_pass reports only that historical threshold. Use blocked prediction and explicit kinematic identifiability checks before physical interpretation."},
    "sources": ["https://arxiv.org/abs/0810.2100", "https://arxiv.org/abs/0810.2125",
                "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.fftconvolve.html",
                "https://docs.astropy.org/en/stable/api/astropy.wcs.WCS.html"]
}
