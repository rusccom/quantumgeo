"""Complex first-order boundary-value system, regular at Lindblad turning points."""
import numpy as np
from scipy.integrate import solve_bvp

from ngc2403_response_check.background import background_values, domain_report


def coefficients(radius, background, settings):
    values = background_values(radius, background)
    omega, kappa2, sound = values["omega"], values["kappa2"], settings["sound_kms"]
    mode = settings["mode"]
    shifted = mode * (omega - settings["pattern_kms_kpc"])
    matrix = np.empty((2, 2, len(radius)), dtype=complex)
    matrix[0, 0] = -2 * mode * omega / (shifted * radius)
    matrix[0, 1] = 1j * (kappa2 - shifted**2) / (shifted * sound)
    matrix[1, 0] = 1j * (mode**2 * sound / (shifted * radius**2) - shifted / sound)
    matrix[1, 1] = -values["log_gradient"] - 1/radius + mode*kappa2/(2*omega*shifted*radius)
    forcing = np.vstack((np.zeros_like(radius), 1j * shifted * values["phi"] / sound**3))
    return matrix, forcing


def ode(radius, state, background, settings):
    matrix, forcing = coefficients(radius, background, settings)
    return np.einsum("ijk,jk->ik", matrix, state) + forcing


def edge_residual(left, right, background, settings):
    if settings["boundary"] == "velocity":
        target = settings.get("edge_u_kms", (0., 0.))
        return np.array([left[1] - target[0]/settings["sound_kms"], right[1] - target[1]/settings["sound_kms"]])
    edge = background["phi"](np.array([settings["inner_kpc"], settings["outer_kpc"]])) / settings["sound_kms"]**2
    return np.array([left[0] - edge[0], right[0] - edge[1]])


def complex_state(values):
    return values[:2] + 1j * values[2:]


def real_ode(radius, state, background, settings):
    values = ode(radius, complex_state(state), background, settings)
    return np.concatenate((values.real, values.imag), axis=0)


def real_boundary(left, right, background, settings):
    values = edge_residual(complex_state(left), complex_state(right), background, settings)
    return np.r_[values.real, values.imag]


def real_jacobian(radius, background, settings):
    matrix = coefficients(radius, background, settings)[0]
    top = np.concatenate((matrix.real, -matrix.imag), axis=1)
    bottom = np.concatenate((matrix.imag, matrix.real), axis=1)
    return np.concatenate((top, bottom), axis=0)


def collocation(background, settings):
    """Keep Newton's quadratic merit function real for complex solutions."""
    radius = np.linspace(settings["inner_kpc"], settings["outer_kpc"], settings["nodes"])
    initial = np.zeros((4, len(radius)))
    fun = lambda r, y: real_ode(r, y, background, settings)
    boundary = lambda left, right: real_boundary(left, right, background, settings)
    jacobian = lambda r, y: real_jacobian(r, background, settings)
    return solve_bvp(fun, boundary, radius, initial, fun_jac=jacobian, tol=settings["tolerance"],
                     bc_tol=settings["tolerance"], max_nodes=20000)


def solve_response(background, settings):
    domain = domain_report(background, settings)
    if not domain["stable_rotating_equilibrium"] or not domain["corotation_free"]:
        return {"success": False, "reason": "equilibrium_or_corotation_guard", "domain": domain, "settings": settings}
    fitted = collocation(background, settings)
    solution = lambda radius, derivative=0: complex_state(fitted.sol(radius, derivative))
    return {"success": bool(fitted.success), "reason": fitted.message, "solution": solution,
            "mesh_nodes": len(fitted.x), "max_collocation_residual": float(np.max(fitted.rms_residuals)),
            "domain": domain, "settings": settings, "background": background}


def amplitudes(radius, solved):
    settings, background = solved["settings"], solved["background"]
    h, u = solved["solution"](radius)
    values = background_values(radius, background)
    omega, shifted = values["omega"], settings["mode"] * (values["omega"] - settings["pattern_kms_kpc"])
    sound = settings["sound_kms"]
    radial = sound * u
    tangential = -settings["mode"] * sound**2 * h / (shifted * radius) + 1j * values["kappa2"] * radial / (2 * omega * shifted)
    return {"radius": radius, "W": sound**2 * h, "U": radial, "V": tangential,
            "S": h - values["phi"] / sound**2, "v0": radius * omega, "surface0": values["surface"]}
