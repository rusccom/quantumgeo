"""Matrix-free spatial feedback modes; never temporal growth rates."""
from time import perf_counter
import numpy as np

from ngc2403_response_check.coupling import (
    DEFAULT as COUPLING_DEFAULT, density_vector, directional_mode, fluid_solution,
    gas_density, initialize, pack, unpack, workspace,
)

DEFAULT = {"steps": 40, "verify_modes": 3, "seconds": 900.,
           "gravity": dict(COUPLING_DEFAULT["gravity"]), "ritz_tolerance": 1e-5}


def mode_options(options):
    if options and set(options)-set(DEFAULT):
        raise ValueError("Unknown mode options: "+str(set(options)-set(DEFAULT)))
    chosen = DEFAULT | (options or {})
    if chosen["steps"] < 2 or chosen["verify_modes"] < 1 or chosen["seconds"] <= 0:
        raise ValueError("Positive budget, at least two steps and one verified mode required")
    return chosen


def density_weights(work):
    radius = work["source"]["radius_kpc"]
    inside = work["inside"]
    edges = np.r_[work["settings"]["inner_kpc"], radius[inside], work["settings"]["outer_kpc"]]
    widths = (edges[2:]-edges[:-2])/2
    weights = radius[inside]*work["source"]["gas_hi_surface0_msun_pc2"][inside]*widths
    if np.any(weights <= 0):
        raise ValueError("The mass-weighted density norm requires positive weights")
    return np.sqrt(weights/np.sum(weights))


def prepare_modes(source, settings, options=None):
    chosen = mode_options(options)
    work = workspace(source, settings, {"seconds": chosen["seconds"], "gravity": chosen["gravity"]})
    forcing = unpack(initialize(work))
    root_weight = density_weights(work)
    if not np.any(abs(forcing) > 0):
        raise ValueError("A nonzero stellar forcing is required for the Krylov seed")
    return {"work": work, "root_weight": root_weight, "forcing": root_weight*forcing,
            "options": chosen, "started": perf_counter(), "scope": "Fixed real pattern speed and homogeneous density edges."}


def feedback_action(vector, context):
    work = context["work"]
    density = gas_density(work, pack(np.asarray(vector)/context["root_weight"]))
    mode = directional_mode(work, work["zero"], density)
    response = unpack(density_vector(work, fluid_solution(work, mode)))
    return context["root_weight"]*response


def initial_arnoldi(seed, steps):
    seed = np.asarray(seed, complex)
    norm = np.linalg.norm(seed)
    if not np.isfinite(norm) or norm == 0 or steps > len(seed):
        raise ValueError("Invalid nonzero seed or Krylov dimension")
    basis = np.zeros((len(seed), steps+1), complex)
    basis[:, 0] = seed/norm
    return {"basis": basis, "images": np.zeros((len(seed), steps), complex),
            "completed": 0, "breakdown": False, "tail_norms": []}


def orthogonal_remainder(vector, basis):
    remainder = vector.copy()
    for _ in range(2):
        remainder -= basis @ (basis.conj().T @ remainder)
    return remainder


def enlarge_arnoldi(state, steps):
    if steps > state["basis"].shape[0] or steps < state["completed"]:
        raise ValueError("Invalid extension dimension")
    extra = steps-state["images"].shape[1]
    if extra > 0:
        state["basis"] = np.pad(state["basis"], ((0, 0), (0, extra)))
        state["images"] = np.pad(state["images"], ((0, 0), (0, extra)))


def extend_arnoldi(context, state, steps):
    enlarge_arnoldi(state, steps)
    for column in range(state["completed"], steps):
        if state["breakdown"]:
            break
        image = feedback_action(state["basis"][:, column], context)
        state["images"][:, column] = image
        remainder = orthogonal_remainder(image, state["basis"][:, :column+1])
        tail = float(np.linalg.norm(remainder))
        state["tail_norms"].append(tail)
        state["completed"] = column+1
        state["breakdown"] = bool(tail <= 1e-13*max(np.linalg.norm(image), 1.))
        if not state["breakdown"]:
            state["basis"][:, column+1] = remainder/tail
    return state


def run_modes(source, settings, options=None):
    context = prepare_modes(source, settings, options)
    state = initial_arnoldi(context["forcing"], context["options"]["steps"])
    extend_arnoldi(context, state, context["options"]["steps"])
    return {"context": context, "arnoldi": state}


def field_counters(context):
    work = context["work"]
    return {key: work[key] for key in ("field_calls", "full_field_calls", "linear_field_calls")}


def physical_mode(vector, context):
    source, inside = context["work"]["source"], context["work"]["inside"]
    values = np.zeros_like(source["radius_kpc"], dtype=complex)
    values[inside] = vector/context["root_weight"]
    return values
