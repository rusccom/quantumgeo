"""Machine-readable assumptions and calculation conventions."""


def method():
    return {
        "completion": "QUMOND is an additional assumed field theory, not derived from full T.",
        "field_equation": "Laplacian(Phi) = div[nu(|grad(Phi_N)|/a0)*grad(Phi_N)]",
        "mu": "mu(x) = x/sqrt(1+x^2); full T equals standard MOND nu_2",
        "nu": "nu(y) = sqrt((1+sqrt(1+4/y^2))/2)",
        "potential": "delta_Phi = -Q2/2 * [(e_hat dot x)^2 - |x|^2/3]",
        "acceleration": "delta_g = Q2 * [(e_hat dot x)*e_hat - x/3]",
        "eta": "eta = g_external_physical/a0; eN = eta^2/sqrt(1+eta^2)",
        "q": "q = 3/2 integral_0^infty dv integral_-1^1 dxi (nu(s)-1) * P",
        "s_and_P": "s=sqrt(eN^2+v^4+2*eN*v^2*xi); P=eN*(3*xi-5*xi^3)+v^2*(1-3*xi^2)",
        "Q2": "Q2 = -3*a0^(3/2)*q/(2*sqrt(GM_sun)); q<0 implies Q2>0",
        "quadrature": "xi -> s -> u=sqrt(s); Gauss-Legendre in u; adaptive v split at sqrt(eN)",
        "baseline": "Subtract angle-independent nu(hypot(eN,v^2))-1; integral P dxi=0 exactly",
        "truncation": "Production v_max=100, no analytic tail correction; vary 30/100/300",
        "disk_mapping": "g_ext = g_Next*nu(hypot(g_Next,2*pi*G*Sigma_b)/a0), Park2026 Eq12",
        "disk_units": "2*pi*G*Sigma_b = 2*pi*GM_sun*Sigma_b_in_Msun_per_pc2 / pc_m^2",
    }


def caveats():
    return [
        "Tests full T embedded in QUMOND with a uniform Galactic external field and a solar point mass.",
        "Primary ge-to-eN mapping is scalar/spherical; the thin-disk mapping is a separate sensitivity calculation.",
        "Disk correction uses a fixed Sigma_b=47 Msun/pc^2; this is not a self-consistent Milky Way model.",
        "The SPARC a0 is a point fit, without a posterior for distances, inclinations or mass-to-light ratios.",
        "Primary ge range follows Desmond2024; formal Gaia +/-3sigma stress range is not a physical prior.",
        "Cassini values and quoted 1sigma errors come from published ephemeris fits; no tracking-data refit here.",
        "The 2014 and 2026 Cassini fits use overlapping data and must not be combined as independent evidence.",
        "Offsets in quoted Cassini sigmas are conditional diagnostics, not total project exclusion significance.",
        "Quadrature error estimates exclude truncation and angular discretization; the convergence table checks both.",
        "A conflict rejects the specified full-T/QUMOND realization and calibration, not all thermodynamic gravity or MOND.",
    ]
