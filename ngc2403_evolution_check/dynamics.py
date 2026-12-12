"""Linear initial-value Euler and continuity, with no corotation division."""
import hashlib
import inspect
import json
import numpy as np

from ngc2403_evolution_check.config import KMS_KPC_TO_MYR
from ngc2403_evolution_check.provenance import digest_array
from ngc2403_evolution_check.radial_derivative import derivative_matrix, norm_weights

SCHEME = "SBP(4,2)"


def operator_digest(work):
    digest = hashlib.sha256((SCHEME+";S_edge=0;U,V_free;canonical-inputs-v2\0").encode("utf-8"))
    for name in ("radius", "derivative", "norm_weights"):
        digest_array(digest, name, work[name])
    digest_array(digest, "KMS_KPC_TO_MYR", KMS_KPC_TO_MYR)
    for function in (equilibrium, state_slices, evolution_operator, ramp, right_hand_side):
        digest.update(inspect.getsource(function).encode("utf-8")+b"\0")
    metadata = {"settings": work["settings"], "pattern": work["pattern"],
                "kernel_input_sha256": work["kernel_input_sha256"]}
    digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def kernel_input_digest(kernel):
    digest = hashlib.sha256(b"ngc2403-fluid-kernel-inputs-v1\0")
    for name in sorted(kernel):
        digest_array(digest, name, kernel[name])
    return digest.hexdigest()


def assembled_operator_digest(work):
    digest = hashlib.sha256((SCHEME+";S_edge=0;U,V_free;v1\0").encode("utf-8"))
    for name in ("radius", "derivative", "norm_weights", "matrix", "forcing"):
        digest_array(digest, name, work[name])
    metadata = {"settings": work["settings"], "pattern": work["pattern"]}
    digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def validate_operator(report, work):
    if report["fluid_scheme"] != SCHEME:
        raise ValueError("Saved evolution uses a different fluid derivative or boundary scheme")
    if report["fluid_operator_sha256"] != operator_digest(work):
        raise ValueError("Saved evolution equations or their exact kernel, derivative, norm, units or settings differ")


def equilibrium(kernel, settings):
    radius, sound2 = kernel["radius"], settings["sound_kms"]**2
    omega2 = (kernel["force0"]+sound2*kernel["log_surface_prime"])/radius
    kappa2 = 3*kernel["force0"]/radius+kernel["force0_prime"]
    kappa2 += sound2*(3*kernel["log_surface_prime"]/radius+kernel["log_surface_second"])
    if np.any(omega2 <= 0) or np.any(kappa2 <= 0):
        raise ValueError("Nonrotating or Rayleigh-unstable background")
    return {"omega": np.sqrt(omega2), "kappa2": kappa2,
            "mass_weight": radius*np.exp(kernel["log_surface"])}


def state_slices(count):
    return slice(0, count), slice(count, 2*count), slice(2*count, 3*count-2)


def evolution_operator(kernel, settings, pattern):
    radius, count = kernel["radius"], len(kernel["radius"])
    derivative, bg = derivative_matrix(radius), equilibrium(kernel, settings)
    insert = np.eye(count)[:, 1:-1]
    enthalpy = settings["sound_kms"]**2*insert+kernel["kernel"]
    shift = -1j*settings["mode"]*(bg["omega"]-pattern)
    matrix = np.zeros((3*count-2, 3*count-2), complex)
    u, v, s = state_slices(count)
    matrix[u, u], matrix[v, v], matrix[s, s] = np.diag(shift), np.diag(shift), np.diag(shift[1:-1])
    matrix[u, v], matrix[v, u] = np.diag(2*bg["omega"]), np.diag(-bg["kappa2"]/(2*bg["omega"]))
    matrix[u, s], matrix[v, s] = -derivative@enthalpy, -1j*settings["mode"]*enthalpy/radius[:, None]
    divergence = derivative*bg["mass_weight"][None, :]/bg["mass_weight"][:, None]
    matrix[s, u], matrix[s, v] = -divergence[1:-1], (-1j*settings["mode"]*np.diag(1/radius))[1:-1]
    forcing = np.r_[-derivative@kernel["star_phi"], -1j*settings["mode"]*kernel["star_phi"]/radius, np.zeros(count-2)]
    return {"matrix": KMS_KPC_TO_MYR*matrix, "forcing": KMS_KPC_TO_MYR*forcing,
            "derivative": derivative, "norm_weights": norm_weights(radius), "background": bg,
            "radius": radius, "settings": settings, "pattern": pattern, "kernel_input_sha256": kernel_input_digest(kernel)}


def ramp(time, duration):
    x = np.clip(time/duration, 0., 1.)
    return x*x*(3-2*x)


def right_hand_side(time, state, work):
    amplitude = work["settings"]["stellar_strength"]*ramp(time, work["settings"]["ramp_myr"])
    return work["matrix"]@state+amplitude*work["forcing"]


def rk4_step(time, state, step, work):
    first = right_hand_side(time, state, work)
    second = right_hand_side(time+step/2, state+step*first/2, work)
    third = right_hand_side(time+step/2, state+step*second/2, work)
    fourth = right_hand_side(time+step, state+step*third, work)
    return state+step*(first+2*second+2*third+fourth)/6


def evolve(work, step=.25, sample_myr=2.):
    duration = work["settings"]["duration_myr"]
    steps = int(np.ceil(duration/step))
    step = duration/steps
    every = max(1, int(round(sample_myr/step)))
    state = np.zeros(len(work["forcing"]), complex)
    times, snapshots = [0.], [state.copy()]
    for index in range(steps):
        state = rk4_step(index*step, state, step, work)
        if not np.all(np.isfinite(state)):
            raise FloatingPointError("Nonfinite time evolution; no clipping or replacement")
        if (index+1) % every == 0 or index == steps-1:
            times.append((index+1)*step)
            snapshots.append(state.copy())
    return np.asarray(times), np.asarray(snapshots)


def unpack_state(state, count):
    u, v, s = state_slices(count)
    density = np.zeros(state.shape[:-1]+(count,), complex)
    density[..., 1:-1] = state[..., s]
    return {"U": state[..., u], "V": state[..., v], "S": density}
