"""Explicit conditional scope of the local fluid-dynamics diagnostic."""

SCOPE = {
    "question": "Can the saved bisymmetric cap5/cap10 velocity profiles describe a smooth steady pattern of inviscid barotropic gas in a conservative force field?",
    "plan": ["Physical-radius analytic spline derivatives", "Density-independent Euler curl condition", "Axisymmetric HI-guide continuity", "Pressure, smoothing and resolution diagnostics"],
    "status": "implemented_and_run",
    "sources": ["https://arxiv.org/html/2306.17780", "https://arxiv.org/html/astro-ph/0703688",
                "https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html",
                "https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.make_smoothing_spline.html"],
    "source_equations": "Borodina et al. 2023 equations1-3: continuity and isothermal Euler. Spekkens-Sellwood2007 equation5: velocity convention.",
    "velocity": "Inertial polar components: u=v_R=-A(R)sin(2psi), v=v_phi=V(R)-T(R)cos(2psi); psi=theta-phi-Omega_p*t. Thus partial_t of each polar scalar component is -Omega_p partial_theta; polar advection already includes the basis terms.",
    "euler": "g_R=u*u_R+(v/R-Omega_p)*u_theta-v*v/R+cs^2*(lnSigma)_R; g_phi=u*v_R+(v/R-Omega_p)*v_theta+u*v/R for an axisymmetric density guide.",
    "curl": "curl(g)=u*omega_R+(v/R-Omega_p)*omega_theta+omega*div(v), omega=(R*v)_R/R-u_theta/R. Constant-cs pressure is a gradient and cannot change curl(g), for any smooth positive density.",
    "pressure": "cs=8,10,12km/s is a constant effective isothermal dispersion, not an inferred thermal temperature. Spatially varying nonbarotropic or anisotropic stress is outside this calculation.",
    "continuity": "For the explicitly axisymmetric guide C/Sigma=div(v)+u*(lnSigma)_R; independent of Omega_p. Nonzero C requires time evolution, sources/sinks or a different density/velocity field under these assumptions.",
    "units": "Physical R in kpc, velocity km/s, Omega_p and C/Sigma km/s/kpc, g (km/s)^2/kpc, curl(g) (km/s)^2/kpc^2. Original nominal B-spline knots are multiplied by saved D/D0 before differentiation.",
    "timescales": "Continuity time is1/RMS(C/Sigma); vorticity residual time is RMS(omega)/RMS(curl(g)). They quantify missing source/time-dependent terms under the assumed model, not a predicted future evolution of the galaxy.",
    "circular_interpolation": "Analytic C2 smoothing spline through saved physical circular speeds; lambda=0.01 kpc^3 baseline, 0 and0.1 sensitivities. These are derivative regularization choices, not observational uncertainties.",
    "density": "Azimuthally averaged HI direct_profile at a declared inclination, smoothed in log surface density. This is a conditional radial guide, not an inferred intrinsic 2D cold-layer density or a guarantee that the HI phase obeys source-free continuity.",
    "geometry": "Saved mass, distance, velocities and geometry remain fixed. Density-guide inclinations63deg, saved inclination and saved+3deg are density-only sensitivities, not self-consistent geometry refits.",
    "domain": "Nominal radii2.3-4.0kpc, converted to physical radii; wide2.18-4.38kpc sensitivity stays inside the fitted B-spline support. Full azimuth, area weighting R dR dtheta.",
    "pattern_speed": "One unrestricted Omega_p minimizes the area-weighted squared curl normalized locally by V^2/R^2. This is a necessary-condition diagnostic, not a measured pattern speed or a dynamically fitted model.",
    "limits": "A failed condition rejects only the exact smooth stationary interpretation of these fitted profiles under the stated assumptions. It cannot exclude gravity, real transient/shocked/multiphase gas, nonbarotropic stress, alternative velocity fields, or data-compatible derivatives. Passing curl is not a source-density/action solution. No likelihood or significance is assigned.",
    "context7": "Unavailable; official SciPy documentation used. Independent algebra review by the parallel quantum-audit agent agreed with all signs and geometric terms."
}
