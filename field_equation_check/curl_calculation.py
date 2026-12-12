"""A conservative Newtonian field need not stay conservative after an algebraic MOND boost."""
import numpy as np
import sympy as sp
from scipy.integrate import quad

from qumond_efe_check.quadrupole import nu_minus_one


def analytic_example():
    x, y, z = sp.symbols("x y z", real=True)
    r = sp.Matrix([x, y, z])
    field = -r / sp.sqrt(r.dot(r)) ** 3 + sp.Matrix([0, 1, 0])
    point = {x: 1, y: 0, z: 0}
    local = field.subs(point)
    norm = sp.sqrt(local.dot(local))
    gradient_norm = field.jacobian([x, y, z]).subs(point).T * local / norm
    s = sp.symbols("s", positive=True)
    nu = sp.sqrt((1 + sp.sqrt(1 + 4 / s ** 2)) / 2)
    curl = sp.diff(nu, s).subs(s, norm) * gradient_norm.cross(local)
    return {"units": "a0=GM=1; length=sqrt(GM/a0); curl unit=a0/length",
            "potential_N": "-1/sqrt(x^2+y^2+z^2)-y", "point": [1, 0, 0],
            "Newtonian_field": [float(value) for value in local],
            "curl_boosted_exact": [str(sp.simplify(value)) for value in curl],
            "curl_boosted": [float(value) for value in curl],
            "implication": "Nonzero curl rules out identifying this algebraic vector field with -grad(Phi)."}


def boosted_field(point):
    point = np.asarray(point, dtype=float)
    field = -point / np.linalg.norm(point) ** 3 + np.array([0.0, 1.0])
    return (1 + nu_minus_one(np.linalg.norm(field))) * field


def edge_integral(start, end):
    displacement = np.asarray(end) - np.asarray(start)
    def along_edge(t):
        return float(np.dot(boosted_field(np.asarray(start) + t * displacement), displacement))
    return quad(along_edge, 0, 1, epsabs=1e-14, epsrel=1e-12)[0]


def circulation(width):
    half = width / 2
    corners = [(1 - half, -half), (1 + half, -half), (1 + half, half), (1 - half, half)]
    pairs = zip(corners, corners[1:] + corners[:1])
    integral = sum(edge_integral(start, end) for start, end in pairs)
    return {"square_width": width, "counterclockwise_circulation": integral,
            "area": width ** 2, "circulation_per_area": integral / width ** 2}


def circulation_convergence(curl_z):
    rows = [circulation(width) for width in (0.2, 0.1, 0.05, 0.025)]
    for row in rows:
        row["relative_difference_from_local_curl"] = abs(row["circulation_per_area"] / curl_z - 1)
    return rows
