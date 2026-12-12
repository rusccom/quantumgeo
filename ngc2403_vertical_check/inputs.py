"""Fixed observations, source profiles, curves and matched line samples."""
import json
import numpy as np
from astropy.io import fits

from gqumond_disk_check.density_profile import radial_profile
from gqumond_disk_check.inclination_profiles import direct_profile
from gqumond_kinematics_check.cube_velocity import noise_estimates
from gqumond_kinematics_check.map_loader import DATA, RESULTS
from gqumond_kinematics_check.theory_projection import galaxy_fit
from ngc2403_forward_check.inputs import ROOT, load_context


def observed_profiles(context):
    sky, indices = context["sky"], context["indices"]
    with fits.open(DATA / "NGC_2403_NA_CUBE_THINGS.FITS", memmap=True) as hdus:
        raw = hdus[0].data[0, :, sky["pixel_y"][indices], sky["pixel_x"][indices]].astype(float)
    baseline, noise = noise_estimates(raw, context["axis"], sky["velocity"][indices])
    with np.load(RESULTS / "spectral_profile_check.npz") as saved:
        background = saved["gaussian_parameters"][saved["accepted"], 3]
    return {"observed_profiles": (raw - baseline[:, None]) / noise[:, None] - background[:, None],
            "observed_background_noise_units": background, "noise_jy_beam": noise}


def load_inputs():
    context = load_context()
    saved = json.loads((ROOT / "ngc2403_forward_check/results/results.json").read_text(encoding="utf-8"))
    empirical = saved["scenarios"]["empirical_control"]["curve"]
    profile = direct_profile("NGC2403", context["theory"]["inclination_deg"])
    guide = radial_profile(profile["radius_kpc"], profile["hi_msun_pc2"])
    context.update(observed_profiles(context))
    context.update({"radial_guide": guide, "distance_ratio": galaxy_fit()["parameters"]["d"],
                    "curves": {"fixed_gravity": context["theory"], "empirical_control": empirical},
                    "prior_control_pass": saved["outcome"]["control_pass"]})
    return context
