import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .free_ring import free_ring
from .response import interacting_ring
from .settings import raw_path, time_grid


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as stream:
            writer(stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write(path, lambda stream: stream.write(payload.encode("utf-8")))


def calculate(size, delta):
    result = free_ring(size, time_grid(size, delta)) if delta == 0 else interacting_ring(size, delta)
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ArithmeticError("Non-finite model output")
    result.update(size=size, delta=delta)
    atomic_write(raw_path(size, delta), lambda stream: np.savez_compressed(stream, **result))
    print(f"Calculated L={size}, delta={delta:g}", flush=True)


def load_case(size, delta):
    with np.load(raw_path(size, delta), allow_pickle=False) as contents:
        return {key: contents[key] for key in contents.files}
