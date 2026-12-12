"""Fixed scenarios and source-bounded interpretation, before examining results."""
from pathlib import Path

OUTPUT = Path(__file__).parent / "results"
SOURCE = "https://arxiv.org/pdf/astro-ph/0203405"
NOMINAL = {"thin_fwhm_kpc": .2, "halo_fwhm_kpc": 2., "halo_fraction": .1,
           "lag_kms": 37.5, "radial_kms": -15., "thin_sigma_kms": 10., "halo_sigma_kms": 35.}

SCOPE = {
    "question": "Bias of matched Gaussian peak relative to a fixed cold midplane circular curve, including finite thickness, lag and radial flow.",
    "selection": "The same 783 accepted positions; no scenario-dependent masking or noise-driven reselection.",
    "scenario_selection": "Finite predefined sensitivity grid; full-beam candidates include the smallest in-sample empirical shape RMS and largest fixed-gravity ring bias. This vertical stage has no held-out validation and does not establish measured layer parameters.",
    "gravity": "Saved final GQUMOND curve and saved empirical circular control, both frozen. Changing emission layers does not change their gravitating mass source or assert gas equilibrium.",
    "geometry": "q points toward the far NE side; SW is near. q=Y*cos(i)+z*sin(i), Y=(q-z*sin(i))/cos(i); R=hypot(X,Y). Heights are physical kpc converted to nominal-distance coordinates with saved distance ratio.",
    "velocity": "vlos=vsys+sin(i)*(vphi*cos(theta)+vR*sin(theta)); vz=0. Cold vphi=Vc(R); halo vphi=max(Vc(R)-lag,0), vR<0 is inflow in the NE-positive convention.",
    "conditional_layers": "For each layer, p(z|X,q) proportional to Sigma(R(z))*Gaussian(z;sigma_z), separately normalized along each ray. Projected layer fractions (1-f,f) multiply the common positive latent 2D brightness.",
    "brightness": "Reuse 30-iteration positive latent projected MOM0. Preserve its ray-integrated brightness before exactly one restoring-beam convolution. The observed LOS projection is not applied to MOM0 twice. Sigma(R) is only a conditional LOS shape guide, not an independently inferred 3D density.",
    "fraction": "f is a conditional projected flux fraction, not a newly measured global 3D mass fraction. 0.05/0.1/0.2 explore sensitivity around the published approximately 10%; not confidence bounds.",
    "radial_guide": "Positive smooth HI annular profile at the saved inclination; common to both layers. No radial halo-fraction fit; inherited curve interpolation/constant continuation retained.",
    "curve_support": "Halo rays can leave the fitted empirical circular-curve interval even when their sky pixels lie in2-4kpc. Point/full-beam LOS-weight fractions are reported separately. Empirical halo shape agreement is conditional on unmeasured constant continuation, not an independent confirmation of vertical structure.",
    "source": SOURCE,
    "literature": "Fraternali2002 section3.2/Table4: halo mass roughly10%, lag25-50 km/s, inflow10-20 km/s, halo dispersion20-50 km/s; halo thickness1-3kpc FWHM, cold thickness<0.4kpc, cold dispersion8-12 km/s. Heights divided by sqrt(8ln2), never treated as Gaussian sigma.",
    "spectral": "Positive Gaussian velocity mixtures. Linear deposition of centers on a velocity grid followed by exact Gaussian channel integrals; 0.5/0.25 km/s grid checked. The 61 released FELO-HEL channels and original Gaussian estimator are retained.",
    "amplitude": "Each model profile is normalized to the observed Gaussian amplitude in original noise units; a conditional nuisance, not flux-cube fitting.",
    "observed_profiles": "Released spectra on matched positions and original robust line-free baseline/noise. Stored arrays subtract the saved Gaussian background; wing reports expose both background conventions and retain negative noise. Peak-aligned shape RMS profiles a constant background within the original +/-3 noise-unit bounds; this is a diagnostic nuisance, not a new likelihood.",
    "numerics": "Broad point-ray sensitivity scan uses33 Gauss-Hermite nodes without a separate convergence certificate for every row. Selected full native-beam calculations use65 nodes; the maximum-bias selected cases are independently checked at129 nodes and0.25km/s velocity-grid spacing. Control-thin spectra must reproduce the old forward implementation within0.02km/s in peaks.",
    "criteria": {"z_ring_difference_kms": .05, "velocity_grid_peak_difference_kms": .02},
    "interpretation": "Conditional emission sensitivity, not a thickness/inflow posterior, hydrodynamical solution, independent-pixel likelihood or theory exclusion. The earlier control_pass field records a historical ring threshold; smooth-curve and ring normal equations differ, so that threshold is not a universal validity or theory-exclusion gate."
}


def scenarios():
    output = {"nominal_layers": dict(NOMINAL), "cold_midplane": NOMINAL | {"thin_fwhm_kpc": 0., "halo_fraction": 0.},
              "cold_finite": NOMINAL | {"halo_fraction": 0.}}
    variants = {"halo_fraction": [.05, .2], "halo_fwhm_kpc": [1., 3.], "lag_kms": [25., 50.],
                "radial_kms": [0., -10., -20.], "halo_sigma_kms": [20., 50.],
                "thin_sigma_kms": [8., 12.], "thin_fwhm_kpc": [.1, .4]}
    for key, values in variants.items():
        for value in values:
            output[f"{key}_{value:g}"] = NOMINAL | {key: value}
    output["strong_layers"] = NOMINAL | {"halo_fraction": .2, "halo_fwhm_kpc": 3., "lag_kms": 50., "radial_kms": -20., "halo_sigma_kms": 50.}
    return output
