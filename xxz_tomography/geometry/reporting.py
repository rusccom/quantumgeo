import csv
import hashlib
import io
import platform

import numpy as np
import scipy

from .figure import draw
from .protocol import GEOMETRY, MEASUREMENTS, MODEL, SOURCES, limits, shared_bit_prices
from .settings import RESULTS, cases, raw_path
from .storage import atomic_write, load_case, write_json
from .summaries import case_tables
from .tomography_comparison import comparison
from .validation import numerical_controls


def gather():
    tables = {"models": [], "profiles": [], "sensitivity": [], "geometry": []}
    for model in cases():
        result = case_tables(load_case(*model))
        for key, rows in result.items():
            tables[key].extend(rows)
    tables["tomography"] = [comparison(row) for row in tables["models"] if row["size"] == 20]
    return tables


def write_table(key, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue().encode("utf-8")
    atomic_write(RESULTS / (key + ".csv"), lambda stream: stream.write(content))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def conclusions(tables):
    model = next(row for row in tables["models"] if row["size"] == 160)
    static = next(row for row in tables["geometry"] if row["size"] == 160 and row["metric"] == "entropy")
    return [
        f"На свободном кольце из 160 спинов отношение длин из энтропии равно {model['entropy_ratio']:.8f}. Отношение времён прихода при основном пороге равно {model['time_ratio']:.6f}.",
        f"При L=160 условие четырёх точек нарушено энтропийным расстоянием на {static['quartet_violations']} из {static['quartets']} четвёрок. Максимальный избыток над единицей составляет {100 * (static['quartet_worst']-1):.4f}%. При разнесении точек хотя бы на L/8 он падает до {100 * (static['coarse_worst']-1):.5f}%.",
        "Указанные скорости распространения относятся к спиновому кольцу. Для гравитационного ускорения галактики нужна отдельная связь с распределением барионной массы.",
    ]


def overview(tables, checks):
    largest = [row for row in tables["models"] if (row["size"], row["delta"]) in
               ((160, 0.), (24, 0.5), (24, 0.8))]
    hashes = {raw_path(*model).name: digest(raw_path(*model)) for model in cases()}
    return dict(model_count=len(tables["models"]), conclusions_ru=conclusions(tables), largest_rings=largest,
                original_tomography=tables["tomography"], numerical_controls=checks,
                model=MODEL, measurements=MEASUREMENTS, geometry=GEOMETRY, scope=limits(),
                placed_tensor_examples=shared_bit_prices(), sources=SOURCES, raw_sha256=hashes,
                environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))


def report():
    tables = gather()
    checks = numerical_controls(tables)
    for key, rows in tables.items():
        write_table(key, rows)
    draw(tables)
    write_json(RESULTS / "summary.json", overview(tables, checks))
    print(f"Verified and summarized {len(tables['models'])} ring calculations.", flush=True)
