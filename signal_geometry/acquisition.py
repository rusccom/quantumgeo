"""Capture the complete first-peak data before fitting any distances."""

import json
import platform
from pathlib import Path

import numpy as np
import scipy

from geometry_prediction.reporting import digest
from xxz_tomography.geometry.arrival import bond_response
from xxz_tomography.geometry.free_ring import free_ring
from xxz_tomography.geometry.storage import atomic_write, write_json

from . import inhomogeneous, interacting
from .detector import DETECTOR, PLAN, VARIANTS, positions, prefix_error, scan


def exchanges(size, mode, amplitude):
    return 1 + amplitude * np.sin(2 * np.pi * mode * (np.arange(size) + .5) / size)


def settings():
    for length in PLAN["homogeneous"]["sizes"]:
        for delta in PLAN["homogeneous"]["deltas"]:
            yield dict(family="homogeneous", size=length, delta=delta)
    for length in PLAN["transport"]["sizes"]:
        for mode, amplitude in PLAN["transport"]["profiles"]:
            yield dict(family="transport", size=length, mode=mode, amplitude=amplitude)


def trace_set(case):
    size = case["size"]
    end = PLAN[case["family"]]["end_over_L"] * size
    step = DETECTOR["time_step"]
    time = np.arange(round(end / step) + 1) * step
    if case["family"] == "transport":
        couplings = exchanges(size, case["mode"], case["amplitude"])
        return dict(time=time, **inhomogeneous.traces(couplings, time))
    if case["delta"]:
        return interacting.sample(size, case["delta"])
    free = free_ring(size, time)
    point = free["point_chi"]
    total = point[:, 0] + point[:, -1] + 2 * point[:, 1:-1].sum(axis=1)
    return dict(time=time, point=point, bond=bond_response(point), entropy=free["entropy"],
                diagnostics={"total_spin_error": float(np.max(abs(total)))})


def measure(case):
    sample = trace_set(case)
    sites, _ = positions(case["size"])
    transport = case["family"] == "transport"
    if transport:
        sites = np.concatenate((sites, -sites))
    record = {} if transport else {"entropy": sample["entropy"][sites]}
    errors = []
    for key in PLAN[case["family"]]["probes"]:
        signal = sample[key][:, sites]
        record[key] = scan(sample["time"], signal)
        errors.append(prefix_error(signal, record[key]))
    diagnostic = dict(**sample["diagnostics"], prefix_error=max(errors))
    if max(errors) > 1e-12 or diagnostic["spin_error" if transport else "total_spin_error"] > 2e-8:
        raise ArithmeticError(f"Signal verification failed: {case}")
    return diagnostic, record


def inputs():
    root = Path(__file__).resolve().parents[1]
    direct = ["detector.py", "acquisition.py", "inhomogeneous.py", "spin_control.py",
              "protocol.json", "interacting.py"]
    files = [root / "signal_geometry" / name for name in direct]
    files += [root / "geometry_prediction" / name for name in ("prediction.py", "protocol.json")]
    names = ("arrival", "entropy", "response", "settings", "spin_sector", "free_ring", "validation")
    files += [root / "xxz_tomography" / "geometry" / f"{name}.py" for name in names]
    files += [root / "xxz_tomography" / name for name in ("xxz.py", "tomography.py")]
    return {p.relative_to(root).as_posix(): digest(p) for p in files}


def acquire(folder):
    sources = inputs()
    checks = {"interacting": interacting.controls(), "inhomogeneous": inhomogeneous.controls()}
    arrays, rows = {}, []
    for index, case in enumerate(settings()):
        diagnostic, data = measure(case)
        rows.append(dict(**case, diagnostics=diagnostic))
        arrays.update({f"{index}_{key}": values for key, values in data.items()})
        print("Measured", case, flush=True)
    if sources != inputs():
        raise RuntimeError("Acquisition code changed during the run")
    path = folder / "peaks.npz"
    atomic_write(path, lambda handle: np.savez_compressed(handle, **arrays))
    write_json(folder / "acquisition.json", dict(input_sha256=sources, checks=checks, cases=rows,
               runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
               layout="case index + probe, variant × [peak time, confirmation index, peak height] × site",
               variants=VARIANTS, peaks_sha256=digest(path)))


def read(folder):
    record = json.loads((folder / "acquisition.json").read_text(encoding="utf-8"))
    path = folder / "peaks.npz"
    if inputs() != record["input_sha256"] or digest(path) != record["peaks_sha256"]:
        raise ArithmeticError("Acquisition provenance mismatch")
    with np.load(path, allow_pickle=False) as arrays:
        return record, {name: arrays[name] for name in arrays.files}
