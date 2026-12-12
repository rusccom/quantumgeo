"""Read the single physical-radius source format supplied by source_check."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"ngc2403_source_check/results"


def load_source(name="source_profiles.csv"):
    table = np.genfromtxt(SOURCE/name, names=True, delimiter=",")
    metadata = json.loads((SOURCE/"source_metadata.json").read_text(encoding="utf-8"))
    source = {key: table[key] for key in ("radius_kpc", "star_surface0_msun_pc2", "gas_surface0_msun_pc2",
                                         "gas_hi_surface0_msun_pc2", "gas_h2_surface0_msun_pc2")}
    source["star_surface2_msun_pc2"] = table["star_surface2_real_msun_pc2"]+1j*table["star_surface2_imag_msun_pc2"]
    source.update({key: metadata[key] for key in ("star_height_kpc", "gas_height_kpc")})
    source["metadata"] = metadata
    source["source_sha256"] = hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()
    source["metadata_sha256"] = hashlib.sha256((SOURCE/"source_metadata.json").read_bytes()).hexdigest()
    source["source_filename"] = name
    return source
