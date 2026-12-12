"""Leave one SPARC galaxy out at a time, refitting each scale on the remaining galaxies."""

import csv
import hashlib
import json
import platform
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy

from forms import dt_form, fit_logA, mcgaugh_form, t_form
from sparc import DATA, build_rar, stacked

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OUTPUT = CODE.parent / "results"
TABLE = OUTPUT / "galaxy_holdout.csv"
MODELS = {"m16": mcgaugh_form, "dt": dt_form, "t": t_form}


def input_hashes():
    sources = {
        "data": (DATA, ("MassModels_Lelli2016c.mrt", "SPARC_Lelli2016c.mrt")),
        "code": (CODE, ("forms.py", "sparc.py", "holdout.py")),
    }
    return {
        f"dm_paper/{group}/{name}": hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for group, (directory, names) in sources.items()
        for name in names
    }


def hold_out(rar, galaxy):
    training = rar.copy()
    gbar, gobs = np.asarray(training.pop(galaxy), dtype=float).T
    train_bar, train_obs = stacked(training)
    row = {"galaxy": galaxy, "n_points": len(gbar)}
    for key, model in MODELS.items():
        log_scale, _ = fit_logA(train_bar, train_obs, model)
        scale = 10.0**log_scale
        residuals = np.asarray_chkfinite(np.log10(model(gbar, scale)) - np.log10(gobs))
        row[f"{key}_scale_m_s2"] = float(scale)
        row[f"{key}_rms_dex"] = float(np.sqrt(np.mean(residuals**2)))
        row[f"{key}_bias_dex"] = float(np.mean(residuals))
    return row


def summary(rms, counts):
    return {
        "point_rms_dex": float(np.sqrt(np.average(rms**2, weights=counts))),
        "equal_galaxy_rms_dex": float(np.sqrt(np.mean(rms**2))),
        "mean_galaxy_rms_dex": float(np.mean(rms)),
        "median_galaxy_rms_dex": float(np.median(rms)),
    }


def compare(first, second, errors):
    difference = errors[first] - errors[second]
    return {
        "first": first,
        "second": second,
        "first_lower_rms": int(np.count_nonzero(difference < 0)),
        "second_lower_rms": int(np.count_nonzero(difference > 0)),
        "equal_rms": int(np.count_nonzero(difference == 0)),
        "median_first_minus_second_rms_dex": float(np.median(difference)),
    }


def methodology():
    return {
        "models": {"m16": "McGaugh et al. (2016)", "dt": "ΔT", "t": "полная T"},
        "split": "По очереди исключаем все точки одной галактики из выборки build_rar().",
        "selection": "i > 30°, Q ≤ 2, σV/V < 0,1. Для диска принято M/L = 0,5, для балджа M/L = 0,7.",
        "fit": "Для каждой модели подбираем один масштаб по всем оставшимся точкам с равными весами.",
        "residual": "log10(g_pred) − log10(g_obs). Смещение равно среднему остатку в dex.",
        "point_rms_dex": "Корень из среднего квадрата остатков по всем исключённым точкам.",
        "equal_galaxy_rms_dex": "Каждая галактика имеет равный вес при усреднении квадратов RMS.",
        "limitations": [
            "Формы моделей уже изучались на тех же данных SPARC. Независимой внешней выборки здесь нет.",
            "Обучающие выборки перекрываются. Подсчёт галактик с меньшей ошибкой служит для сравнения.",
            "Наблюдательные ковариации не оценивались. Вывод о значимости различий не делается.",
        ],
    }


def report(rows):
    counts = np.asarray([row["n_points"] for row in rows])
    errors = {key: np.asarray([row[f"{key}_rms_dex"] for row in rows]) for key in MODELS}
    return {
        "n_galaxies": len(rows),
        "n_points": int(counts.sum()),
        "method": methodology(),
        "models": {key: summary(rms, counts) for key, rms in errors.items()},
        "comparisons": [compare(a, b, errors) for a, b in combinations(MODELS, 2)],
        "input_sha256": input_hashes(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "per_galaxy_csv": TABLE.relative_to(ROOT).as_posix(),
    }


def main():
    rar = build_rar()
    rows = [hold_out(rar, galaxy) for galaxy in rar]
    result = report(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result["csv_sha256"] = hashlib.sha256(TABLE.read_bytes()).hexdigest()
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    TABLE.with_suffix(".json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["models"], indent=2))


if __name__ == "__main__":
    main()
