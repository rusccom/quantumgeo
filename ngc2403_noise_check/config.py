"""Fixed estimation masks and bounded covariance choices."""
from pathlib import Path

OUTPUT = Path(__file__).parent / "results"
MASKS = (60., 80., 100.)
BINS = ((0., 9.), (9., 13.), (13., 18.), (18., 25.), (25., 35.), (35., 60.), (60., 120.), (120., 240.))
SCOPE = {
    "selection": "All 783 previously accepted positions and all 61 released channels; no noise-dependent reselection.",
    "normalization": "Original per-ray noise_estimates MAD and median outside50km/s from moment1 are retained. Noise simulations are in the same normalized units as saved Gaussian amplitudes; multiply each row by noise_jy_beam for raw Jy/beam.",
    "mask": "Correlation calibration uses abs(channel-reference)>80km/s;60/100km/s are sensitivity masks. These are kinematic candidate off-line regions, not an independently certified absence of all broad HI emission.",
    "spectral": "Short-lag empirical correlation through lag4, Toeplitz continuation with longer lags zero, at least10% shrinkage toward identity and eigenvalue-bounded additional shrinkage if necessary. Channel index stationarity is approximate on the FELO-HEL axis.",
    "spatial": "Gaussian restoring-beam autocorrelation B=exp[-2ln2*((delta_major/FWHM_major)^2+(delta_minor/FWHM_minor)^2)]. S=(1-a-c)I+aB+c11T; nonnegative a,c fitted descriptively to equal-weight distance bins, capped at a+c<=0.95. This is not a dirty-beam noise derivation.",
    "common_mode": "Long-range raw correlations and channel means motivate a coherent spatial floor. One cube cannot distinguish random common modes, deterministic calibration/baseline residuals, or faint emission; this separable interpretation is conditional. Centered and beam-only alternatives expose this ambiguity.",
    "scale": "A pooled normalized off-line second moment sets common normalized_std. Original per-row MAD estimates are noisy and are conditioned on, not re-estimated inside each generated realization.",
    "tails": "Observed beyond-3sigma fractions are reported against the Gaussian reference. Their excess can reflect noisy MAD normalization, non-Gaussian noise, baseline residuals or faint emission; the simulator does not claim those tails are Gaussian or model their cause.",
    "simulation": "Gaussian matrix-normal realization D Lspatial Z Lchannel.T; PSD and factor reconstruction are checked, no47763-square covariance is formed. Whiten returns solve(Lspatial,D^-1 residual) solve(Lchannel.T).",
    "support": "Counts of pixel-channel products are not independent sample counts. Channel effective ranks and spatial effective rank are model-conditional summaries, not degrees of freedom or significance calibrations.",
    "interpretation": "Reproducible synthetic-noise sensitivity, not a uniquely measured likelihood. Stationarity, Gaussian tails, separability and treatment of common structure remain assumptions; no precise p-values or theory exclusion follow.",
    "documentation": ["https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.toeplitz.html", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html"]
}
