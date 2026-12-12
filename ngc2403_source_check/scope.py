"""Independent imaging source conventions and limits."""

SCOPE = {
    "source": "SINGS IRAC1 image plus Gaia DR3 astrometric foreground selection; independent of fitted velocities. IRAC4 only supplies a dust-sensitive masking alternative.",
    "sources": ["https://irsa.ipac.caltech.edu/data/SPITZER/SINGS/galaxies/ngc2403.html", "https://irsa.ipac.caltech.edu/data/SPITZER/SINGS/doc/sings_fourth_delivery_v2.pdf",
                "https://irsa.ipac.caltech.edu/data/SPITZER/SINGS/doc/sings_ascii_info.html", "https://arxiv.org/html/1606.09251",
                "https://irsa.ipac.caltech.edu/docs/knowledgebase/spitzer_irac.html", "https://gea.esac.esa.int/archive/"],
    "coordinates": "X=east*sin(PA)+north*cos(PA); Y=(-east*cos(PA)+north*sin(PA))/cos(i), NE positive; theta=atan2(Y,X). Radius physical at saved distance. Older bisymmetric/dynamics diagnostics used reflected SW theta and are not an inflow-direction inference.",
    "complex_convention": "Sigma=Sigma0+Re[Sigma2*exp(2i*theta_NE)]; Sigma2=cosine_coefficient-i*sine_coefficient; overdensity phase=-arg(Sigma2)/2 mod pi.",
    "wcs": "Core TAN CD/CRPIX/CRVAL of final drizzle mosaic, 0.75arcsec native pixels. Inherited detector SIP and PXSCAL~1.22arcsec are not re-applied: SINGS delivery explicitly states drizzle already applies geometric distortion/rotation and resamples to0.75arcsec. Gaia-to-image peak diagnostics retained.",
    "foreground": "Gaia G<20 and parallax/error>5 or either proper-motion component/error>5; propagated from2016 to FITS MJD epoch. Circular radii8*10^[.12(16-G)]arcsec clipped8-100arcsec; 1.5x radius sensitivity. This does not guarantee removal of all background galaxies or diffraction spikes.",
    "sky": "FITS BACK_SUB=True. Fit residual sky using Gaia-masked12<R<25kpc regions; constant primary, plane sensitivity. Weight map is coverage only, not inverse variance.",
    "harmonics": "0.2physical-kpc annuli,72 azimuth cells; fit m0 throughm4 simultaneously to actual cell-mean angular basis. Equal occupied-cell weights. Twelve-sector delete-one jackknife is descriptive angular sensitivity, not a formal independent-pixel uncertainty.",
    "mass_normalization": "Main Sigma_star0 is published SPARC radial photometry with the existing flux-preserving synthetic inclination reprojection, saved M/L and physical distance scaling. Independently measured IRAC1 m2/I0 multiplies that declared Sigma0. This is a hybrid measured-shape/prescribed-radial-mass source, not an independently dust-cleaned full stellar mass map.",
    "gas": "HI direct_profile uses0.020 conversion including helium; fixed saved HI factor. Gaussian smoothing of log Sigma with sigma0.25physical kpc, then one global normalization preserves the original gas mass. NGC2403 H2 source is zero and exported separately. Same chosen gas source is supplied to gravity and fluid.",
    "regularization": "All accepted full-rank rings with>=75percent azimuth coverage andI0>=.01MJy/sr enter complex radial Gaussian smoothing. Interior to the first measured ring, multiply by6x^2-8x^3+3x^4 (x=R/Rfirst), giving C2 joins and O(R^2) central behavior. Quintic C2 outer taper across1.5kpc ends at reliable image support. If needed, one recorded global factor ensures|Sigma2/Sigma0|<=.95. Raw coefficients retained; no phase alignment with velocities.",
    "continuation": "Table extends0-30physical kpc. m2 is exactly zero beyond declared taper. m0 profiles use existing positive log-spline/exponential radial tails; gas smoothing calculated to60kpc before export. Solvers must not add another m2 taper.",
    "limits": "IRAC1 is a stellar-light proxy with residual dust, young stars, masks and deprojection uncertainty. No ICA-cleaned S4G map of NGC2403 was present in the public galaxy directory. Inclination63deg is a source-geometry sensitivity, not a statistical error. No nonaxisymmetric gas, bulge or halo source is inferred here.",
    "context7": "Unavailable; official Astropy/SciPy documentation used."
}
