"""One gas-height receiver for equilibrium, stellar forcing and gas feedback."""
import numpy as np

from ngc2403_gravity_response.linear import linear_harmonic
from ngc2403_gravity_response.receiver import prepare_receiver, project_receiver
from ngc2403_gravity_response.solver import solve_response

PROJECTION = "fixed_gas_height_average_v1"


def validate_projection(report, source):
    saved, settings = report["projection"], report["settings"]
    if saved["kind"] != PROJECTION or saved["receiver_height_kpc"] != source["gas_height_kpc"]:
        raise ValueError("The evolution kernel must use the current gas-height receiver")
    if any(saved[key] != settings[key] for key in ("receiver_order", "background_spacing_kpc")):
        raise ValueError("Projection metadata disagrees with kernel settings")


def receiver_for(work, mode, radius):
    prepared = work["prepared"]
    return prepare_receiver(prepared["radius_kpc"], prepared["bases"][mode], radius,
                            work["source"]["gas_height_kpc"], work["settings"]["receiver_order"])


def background_radius(settings):
    lower = max(settings["inner_kpc"]-.25, settings["inner_kpc"]/2)
    upper = settings["outer_kpc"]+.5
    count = int(np.ceil((upper-lower)/settings["background_spacing_kpc"]))+1
    return np.linspace(lower, upper, count)


def averaged_background(work):
    radial = background_radius(work["settings"])
    field = solve_response(work["prepared"])
    receiver = receiver_for(work, 0, radial)
    projected = project_receiver(field["harmonics"][0], receiver)
    zero = np.zeros_like(radial, dtype=complex)
    return {"radius_kpc": radial, "g0_kms2_kpc": projected["first"].real,
            "phi0_kms2": projected["potential"].real, "phi2_kms2": zero, "dphi2_kms2_kpc": zero,
            "phi4_kms2": zero, "dphi4_kms2_kpc": zero}


def averaged_tangent(star, gas, work):
    harmonic = linear_harmonic(work["prepared"], star, gas)
    field = project_receiver(harmonic, work["receiver"])
    return {"radius_kpc": work["radius"], "phi2_kms2": field["potential"],
            "dphi2_kms2_kpc": field["first"]}


def averaged_stellar(work):
    radius = background_radius(work["settings"])
    harmonic = linear_harmonic(work["prepared"], work["source"]["star_surface2_msun_pc2"], work["zero"])
    field = project_receiver(harmonic, receiver_for(work, 2, radius))
    return {"radius_kpc": radius, "phi2_kms2": field["potential"], "dphi2_kms2_kpc": field["first"]}


def averaged_full(field, work, radius):
    result = {mode: project_receiver(field["harmonics"][mode], receiver_for(work, mode, radius))
              for mode in (0, 2, 4)}
    return {"radius_kpc": radius, "g0_kms2_kpc": result[0]["first"].real,
            "phi0_kms2": result[0]["potential"].real, "phi2_kms2": result[2]["potential"],
            "dphi2_kms2_kpc": result[2]["first"], "phi4_kms2": result[4]["potential"],
            "dphi4_kms2_kpc": result[4]["first"]}


def projection_metadata(work):
    return {"kind": PROJECTION, "receiver_height_kpc": float(work["source"]["gas_height_kpc"]),
            "receiver_order": work["settings"]["receiver_order"],
            "background_spacing_kpc": work["settings"]["background_spacing_kpc"],
            "height_quadrature": {key: work["receiver"][key] for key in
                                  ("quadrature", "height_extent", "omitted_weight", "quadrature_weight_sum")},
            "source_shape": "sech^2(z/h_g)/(2*h_g), fixed h_g and z-independent horizontal velocity",
            "receiver": "Integral of the same gas vertical shape times the 3D potential; cylindrical force includes radial and angular derivatives.",
            "discrete_scope": "Continuous conjugate height projection with natural-cubic density lift and radial collocation. A discrete gravity-energy identity is not established by this projection alone."}
