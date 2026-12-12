"""Fixed physical interpretation and numerical criteria for the gravity response."""
SCOPE = {
    "law": "Milgrom2023 GQUMOND P=(U/D) Q(D/a0^2), U=p.p, D=U+ell^2 H:H, standard nu2 and Q(0)=0; isolated boundary condition.",
    "primary_source": "https://arxiv.org/html/2305.01589",
    "equation": "Delta psi=4piG rho; Delta Phi=div(alpha p)-partial_i partial_j(ell^2 beta H_ij), alpha=nu(s)-(1-f)C, beta=fC, f=U/D,C=nu(s)-Q(s^2)/s^2.",
    "source": "Measured/source-reconstructed stellar surface0 and complex surface2, plus gas surface0 and optional complex gas2. Each finite-thickness component has rho=Sigma/(2h) sech^2(z/h). No dark halo or algebraic nu*g replacement is mixed into this law.",
    "azimuth": "X=major axis, Y=(-east*cosPA+north*sinPA)/cosi, NE-positive. Sigma=Sigma0+Re[Sigma2 exp(2i theta_NE)]. For m>0, amplitudes are twice the complex Fourier coefficients.",
    "input_regularization": "Input m2 already vanishes as R^2 at the center and has its stated outer taper. The solver adds no taper; complex ratio is cubic-interpolated with zero endpoint derivatives and vanishes outside the last source radius. Surface0 uses a positive log-cubic interpolation and the existing finite exponential tail convention.",
    "source_positivity": "Each supplied component has positive Sigma0, |Sigma2|<=Sigma0, finite positive height; interpolated 3D source ratios are checked too. Failed positivity stops the calculation rather than clipping it.",
    "method": "Associated-Legendre Newtonian m0/m2 solution followed by full 3D orthonormal gradient/Hessian, azimuthal action evaluation and weak Green projection. Hessian rphi/thetaphi terms and local potential term -normalization*T0 are retained.",
    "harmonics": "The nonlinear physical m0, m2 and m4 are projected from the same action and source. This is not a linearized action; subsequent m2 gas dynamics still needs its own small-response/truncation checks. Harmonics beyondm4 are omitted from exports.",
    "boundary": "Newtonian potential is isolated. Deep-MOND m0 potential has an arbitrary outer-cutoff-dependent additive constant; forces and m>=2 potentials are the quantities compared. Inner/outer domain sensitivity is reported explicitly.",
    "units": "Physical kpc, km/s and Msun throughout; surface inputs Msun/pc^2 are multiplied by1e6. a0 is (km/s)^2/kpc; ell is physical kpc, not nominal-distance coordinates.",
    "scope": "Conditional source-to-potential prediction. No fit to observed streaming velocities, no theorem of orbital/fluid stability, and no conclusion about universal model viability. ell190pc is a separate sensitivity, not a universal optimum.",
    "length_comparison": "ell0 versus0.1pc is computed with the complete action on the same numerical grid. Its very small difference is a cancellation diagnostic below the total-field discretization error, not a rigorous independent error bound or a reason to silently replace the implemented law.",
    "criteria": {"local_domain_kpc": [2., 4.], "local_speed_change_kms": .05, "potential2_change_relative_to_peak": .005, "force2_change_relative_to_peak": .01}
}
