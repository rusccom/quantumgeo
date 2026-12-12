"""Actual physical sky coordinates and the restoring-beam covariance."""
import numpy as np

from gqumond_kinematics_check.theory_projection import galaxy_fit
from ngc2403_forward_check.emission import beam_stencil, sampled_image


def sky_transform(context):
    angle = np.deg2rad(context["theory"]["pa_deg"])
    scale = 3.16e3 * galaxy_fit()["parameters"]["d"] / 206264.80624709636
    return scale * np.array([[np.sin(angle), np.cos(angle)], [-np.cos(angle), np.sin(angle)]])


def beam_covariance(context):
    beam = context["sky"]["beam"]
    angle = np.deg2rad(beam["pa_deg"])
    directions = np.array([[np.sin(angle), np.cos(angle)], [np.cos(angle), -np.sin(angle)]])
    widths = np.array([beam["major_arcsec"], beam["minor_arcsec"]]) / np.sqrt(8 * np.log(2))
    axes = sky_transform(context) @ directions @ np.diag(widths)
    return axes @ axes.T


def observation_operator(context, noise):
    sky = np.column_stack([context["sky"][key][context["indices"]] for key in ("east", "north")])
    return {"position": sky @ sky_transform(context).T, "beam_covariance": beam_covariance(context),
            "axis": context["axis"], "noise_jy_beam": noise["noise_jy_beam"]}


def quadrature_positions(context, sampling):
    region = context["region"]
    stencil = beam_stencil(region["header"], sampling)
    y = region["sample_y"][:, None] + stencil["dy"].ravel()
    x = region["sample_x"][:, None] + stencil["dx"].ravel()
    sky = np.stack([sampled_image(region[key], np.array([y, x])) for key in ("east", "north")], axis=-1)
    return sky @ sky_transform(context).T, stencil["kernel"].ravel()
