"""Homogeneous Newtonian height-projection integrals, separate from GQ runtime."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from ngc2403_evolution_check.config import OUTPUT

WAVENUMBERS = (.01, .1, .3, 1., 3., 10., 100.)
ORDERS = (128, 256, 512)
SCOPE = {
    "model": "Homogeneous Newtonian horizontal Fourier mode; t=z/h, q=|k|h, f(t)=sech^2(t)/2, integral f dt=1. This is an analytic dimensional-reduction illustration, not a measured NGC2403 correction or a GQUMOND calculation.",
    "potential": "deltaPhi_mid=-(2pi G/|k|)deltaSigma A(q); deltaPhi_column=-(2pi G/|k|)deltaSigma B(q). A is a finite-height source with a midplane receiver; B uses the same finite-height weight for source and receiver.",
    "definitions": "A(q)=integral f(t) exp(-q|t|)dt. B(q)=double integral f(t)f(s)exp(-q|t-s|)dt ds=2 integral_0^infinity C(u)exp(-qu)du.",
    "convolution_derivation": "Set x=tanh(t), a=tanh(u). Then C(u)=(1-a^2)/4 integral_-1^1 (1-x^2)/(1+a*x)^2 dx=(1-a^2)(u-a)/a^3=(u coth(u)-1)csch^2(u); C(0)=1/3. This own derivation is checked against direct numerical convolution.",
    "independent_double_integral": "x=tanh(t), y=tanh(s) make f(t)dt=dx/2. Symmetry gives B=1/2 integral_-1^1 dx integral_-1^x dy exp[-q(atanh(x)-atanh(y))]. Gauss-Legendre rules on the triangular square do not use the analytic convolution.",
    "asymptotics": "A(0)=B(0)=1; A'(0)=-E|t|=-ln2, B'(0)=-E|t-s|=-1. Laplace localization gives qA(q)->2f(0)=1 and qB(q)->2C(0)=2/3.",
    "numerics": "Adaptive one-dimensional quadrature uses scaled v=max(1,q)*t, with absolute tolerance 1e-13 and relative tolerance 1e-12. Independent direct A and triangular double B use 128/256/512 Gaussian nodes. Small-u C uses its even Taylor series to avoid subtractive cancellation.",
    "limits": "Both Newtonian horizontal kernels are symmetric for constant h; reciprocity alone does not make the midplane kernel the fixed-column energy derivative. No claim is made about a variable-height disk, an inhomogeneous modified-gravity background, observed velocities or dynamical stability.",
    "context7": "Unavailable in the tool catalog; official SciPy quad/roots_legendre documentation used."}


def density(t):
    exponential = np.exp(-2*np.abs(t))
    return 2*exponential/(1+exponential)**2


def convolution(u):
    u = abs(u)
    if u < .02:
        return 1/3+u*u*(-2/15+u*u*(2/63+u*u*(-4/675+u*u*(2/2079-2764*u*u/19348875))))
    exponential = np.exp(-2*u)
    return (u*(1+exponential)/(1-exponential)-1)*4*exponential/(1-exponential)**2


def laplace_even(function, q):
    scale = max(1., q)
    integrand = lambda value: 2*function(value/scale)*np.exp(-q*value/scale)/scale
    return quad(integrand, 0., np.inf, epsabs=1e-13, epsrel=1e-12, limit=200)


@lru_cache(maxsize=3)
def gaussian_nodes(order):
    return roots_legendre(order)


def direct_single(q, order):
    nodes, weights = gaussian_nodes(order)
    x = (nodes+1)/2
    return float(np.sum(weights*np.exp(-q*np.arctanh(x)))/2)


@lru_cache(maxsize=3)
def triangular_grid(order):
    nodes, weights = gaussian_nodes(order)
    y = -1+(nodes[:, None]+1)*(nodes[None, :]+1)/2
    separation = np.arctanh(nodes[:, None])-np.arctanh(y)
    measure = weights[:, None]*weights[None, :]*(nodes[:, None]+1)/4
    return separation, measure


def direct_double(q, order):
    separation, measure = triangular_grid(order)
    return float(np.sum(measure*np.exp(-q*separation)))


def factor_record(q):
    first, first_error = laplace_even(density, q)
    second, second_error = laplace_even(convolution, q)
    direct = [{"order": order, "A": direct_single(q, order), "B": direct_double(q, order)} for order in ORDERS]
    for item in direct:
        item.update(relative_A_difference=item["A"]/first-1, relative_B_difference=item["B"]/second-1)
    return {"q": q, "A_midplane": first, "B_column_average": second, "B_over_A": second/first,
            "column_minus_midplane_fraction": second/first-1,
            "adaptive_absolute_error_estimates": {"A": first_error, "B": second_error}, "direct_quadrature": direct,
            "direct_256_to512_relative_change": {key: direct[-1][key]/direct[-2][key]-1 for key in ("A", "B")}}


def convolution_records():
    records = []
    for u in (0., .001, .01, .1, .3, 1., 3., 10.):
        direct, error = quad(lambda t: density(t)*density(t+u), -np.inf, np.inf,
                             epsabs=1e-16, epsrel=1e-12, limit=200)
        formula = convolution(u)
        records.append({"u": u, "formula": formula, "direct_convolution": direct,
                        "relative_difference": formula/direct-1, "direct_absolute_error_estimate": error})
    return records


def first_moments():
    a = quad(lambda t: 2*t*density(t), 0., np.inf, epsabs=1e-13, epsrel=1e-12)[0]
    b = quad(lambda u: 2*u*convolution(u), 0., np.inf, epsabs=1e-13, epsrel=1e-12)[0]
    cdf = quad(lambda t: 2*np.exp(-2*abs(t))/(1+np.exp(-2*abs(t)))**2,
               -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12)[0]
    independent = [{"order": order, "mean_absolute_separation": float(np.sum(np.multiply(*triangular_grid(order))))}
                   for order in ORDERS]
    return {"A_prime0_from_first_moment": -a, "A_prime0_exact": -float(np.log(2)),
            "B_prime0_from_convolution_moment": -b, "B_prime0_from_CDF_identity": -cdf,
            "B_prime0_exact": -1., "direct_double_first_moment_refinement": independent,
            "CDF_identity": "E|t-s|=2 integral F(t)[1-F(t)]dt, F=(1+tanh t)/2; integrand=sech^2(t)/2."}


def asymptotic_records():
    small = [{"q": q, "A_secant_slope": (laplace_even(density, q)[0]-1)/q,
              "B_secant_slope": (laplace_even(convolution, q)[0]-1)/q} for q in (.001, .0001, .00001)]
    large = [{"q": q, "qA": q*laplace_even(density, q)[0],
              "qB": q*laplace_even(convolution, q)[0]} for q in (100., 1000., 10000.)]
    return {"small_q": small, "large_q": large, "first_moments": first_moments(),
            "normalization": {"A0": laplace_even(density, 0.)[0], "B0": laplace_even(convolution, 0.)[0],
                              "B0_direct_double": direct_double(0., ORDERS[-1]), "C0": convolution(0.)}}


def validation(rows, correlations, asymptotic):
    direct = max(abs(row["direct_quadrature"][-1][key]) for row in rows for key in ("relative_A_difference", "relative_B_difference"))
    refinement = max(abs(value) for row in rows for value in row["direct_256_to512_relative_change"].values())
    moments = asymptotic["first_moments"]
    checks = {"direct_convolution_formula": max(abs(row["relative_difference"]) for row in correlations) < 1e-10,
              "normalization": max(abs(asymptotic["normalization"][key]-1) for key in ("A0", "B0", "B0_direct_double")) < 1e-11,
              "independent_single_and_double_integrals": direct < 1e-6, "Gaussian_refinement": refinement < 1e-6,
              "A_thin_slope": abs(moments["A_prime0_from_first_moment"]+np.log(2)) < 1e-11,
              "B_thin_slope": max(abs(moments[key]+1) for key in ("B_prime0_from_convolution_moment", "B_prime0_from_CDF_identity")) < 1e-11,
              "high_q_limits_at10000": max(abs(asymptotic["large_q"][-1]["qA"]-1), abs(asymptotic["large_q"][-1]["qB"]-2/3)) < 1e-7,
              "column_factor_below_midplane_at_requested_q": all(0 < row["B_column_average"] < row["A_midplane"] < 1 for row in rows)}
    checks = {key: bool(value) for key, value in checks.items()}
    return {"checks": checks, "all_pass": all(checks.values()), "maximum_direct_integral_relative_difference": direct,
            "maximum_256_to512_relative_change": refinement,
            "scope": "Numerical identities and asymptotics of this homogeneous Newtonian integral only; no observational or GQ-model acceptance criterion."}


def save_table(rows):
    keys = ("q", "A_midplane", "B_column_average", "B_over_A", "column_minus_midplane_fraction")
    path = OUTPUT/"Newtonian_projection_control.csv"
    np.savetxt(path, [[row[key] for key in keys] for row in rows],
               delimiter=",", header=",".join(keys), comments="")
    return path


def save_report(report, rows, code_start):
    table = save_table(rows)
    code_saved = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report.update(source_code_sha256=code_saved, source_code_sha256_at_start=code_start,
                  csv_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
                  execution_binding_established=code_start == code_saved,
                  capture_scope="Script hashes captured before quadratures and at save; CSV hash captured after writing. Execution binding requires identical start/save script hashes.")
    (OUTPUT/"Newtonian_projection_control.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def run():
    started = perf_counter()
    code_start = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows, correlations, asymptotic = [factor_record(q) for q in WAVENUMBERS], convolution_records(), asymptotic_records()
    report = {"status": "completed_Newtonian_height_projection_control", "scope": SCOPE, "factors": rows,
              "convolution_formula_controls": correlations, "asymptotics": asymptotic,
              "validation": validation(rows, correlations, asymptotic), "runtime_seconds": perf_counter()-started,
              "physical_hypothesis_validated": False, "GQUMOND_runtime_changed": False,
              "documentation": ["https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html",
                                "https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.roots_legendre.html"]}
    save_report(report, rows, code_start)
    print(json.dumps({"validation": report["validation"], "factors": [{key: row[key] for key in ("q", "A_midplane", "B_column_average", "B_over_A")} for row in rows]}))
    return report


if __name__ == "__main__":
    run()
