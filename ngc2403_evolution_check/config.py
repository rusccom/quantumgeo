"""Initial-value controls with an explicit, regular corotation crossing."""
from pathlib import Path

OUTPUT = Path(__file__).parent / "results"
KMS_KPC_TO_MYR = 1.022712165045695e-3
BASE = {"inner_kpc": .5, "outer_kpc": 12., "sound_kms": 10., "mode": 2,
        "nodes": 257, "stellar_strength": .005, "ramp_myr": 50., "duration_myr": 300.,
        "source_spacing_kpc": .0015625, "receiver_order": 64, "background_spacing_kpc": .005}
GRAVITY = {"radial_count": 1801, "max_degree": 512, "angular_count": 768,
           "ell_kpc": .0001, "a0_kms2_kpc": 5307.022501902667,
           "radial_refinement": {"inner_kpc": .25, "outer_kpc": 12.5, "step_kpc": .0025}}
SCOPE = {"equations": "dU/dt=-im(Omega-Omega_p)U+2Omega V-dW/dR; dV/dt=-im(Omega-Omega_p)V-kappa²U/(2Omega)-imW/R; dS/dt=-im(Omega-Omega_p)S-div(R Sigma0 U)/(R Sigma0)-imV/R; W=Phi_star(t)+J[S]+cs²S.",
         "initial": "U=V=S=0, with smooth cubic stellar amplitude ramp from zero to the declared control strength. No fitted damping or division by Omega-Omega_p.",
         "boundary": "S=0 on both finite annulus edges, unconstrained U and V. A reflecting pressure boundary control, not a measured galaxy boundary or an outgoing-wave condition.",
         "discretization": "One diagonal-norm SBP(4,2) derivative: fourth-order interior and second-order four-row boundary closures. Pressure gradient and Gamma-weighted divergence use the same D; HD+D^T H=B. Endpoint continuity equations are replaced by S=0. The weighted interior harmonic balance includes H0*(D F)0+HN*(D F)N in addition to F0-FN; it is not an exact pointwise-edge flux balance. Potential uses the same analytic GQUMOND variation. Temporal, fluid spatial and source/gravity refinement are separate checks.",
         "source_edges": "Tabulated perturbation is zero outside the annulus. The common source cubic interpolation can ring slightly across an edge between samples; leakage is measured separately rather than claimed exactly absent.",
         "gravity": "Fixed gas-height averaged equilibrium, stellar forcing and m2 gas response from the same 3D action. The fixed sech² vertical profile is the source lift and receiving weight. Natural-cubic collocation does not yet establish a discrete gravity-energy theorem; vertical balance and nonlinear monopole/higher-mode evolution remain unverified.",
         "interpretation": "A conditional linear initial-value experiment through corotation. No exact nonlinear gas solution, global stability theorem or observed-galaxy fit is claimed.",
         "pattern": "Literature pattern speeds are method-dependent sensitivities, not assumed exact measurements of this IRAC m2 pattern.",
         "context7": "Unavailable in tool inventory; official SciPy documentation consulted."}
