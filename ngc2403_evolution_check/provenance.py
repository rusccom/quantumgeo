"""Identities for the actual sampled source and fixed runtime dependencies."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ARRAYS = ("radius_kpc", "star_surface0_msun_pc2", "gas_surface0_msun_pc2",
                 "gas_hi_surface0_msun_pc2", "gas_h2_surface0_msun_pc2", "star_surface2_msun_pc2")
DEPENDENCIES = ("ngc2403_evolution_check/kernel.py", "ngc2403_evolution_check/source_sampling.py",
                "ngc2403_evolution_check/provenance.py", "ngc2403_evolution_check/config.py",
                "ngc2403_gravity_response/__init__.py", "ngc2403_gravity_response/inputs.py",
                "ngc2403_gravity_response/solver.py", "ngc2403_gravity_response/action.py",
                "ngc2403_gravity_response/harmonics.py", "ngc2403_gravity_response/newtonian.py",
                "ngc2403_gravity_response/weak.py", "ngc2403_gravity_response/linear.py",
                "ngc2403_gravity_response/receiver.py", "ngc2403_evolution_check/height_fields.py",
                "ngc2403_gravity_response/radial_grid.py", "gqumond_disk_check/density_profile.py",
                "gqumond_disk_check/disk_model.py", "gqumond_disk_check/multipoles.py",
                "gqumond_screening_check/response.py", "qumond_efe_check/quadrupole.py")


def digest_array(digest, name, value):
    dtype = "<c16" if np.iscomplexobj(value) else "<f8"
    array = np.ascontiguousarray(value, dtype=dtype)
    if not np.all(np.isfinite(array)):
        raise ValueError("Cannot identify a source containing nonfinite values")
    header = json.dumps({"name": name, "shape": array.shape, "dtype": dtype}, sort_keys=True, separators=(",", ":"))
    digest.update(header.encode("utf-8")+b"\0")
    digest.update(array.tobytes(order="C"))


def source_digest(source):
    digest = hashlib.sha256(b"ngc2403-derived-source-v1\0")
    for name in SOURCE_ARRAYS:
        digest_array(digest, name, source[name])
    if "gas_surface2_msun_pc2" in source:
        digest_array(digest, "gas_surface2_msun_pc2", source["gas_surface2_msun_pc2"])
    for name in ("star_height_kpc", "gas_height_kpc"):
        digest_array(digest, name, source[name])
    return digest.hexdigest()


def implementation_hashes():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in DEPENDENCIES}
