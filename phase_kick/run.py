import argparse
import hashlib
import platform
from pathlib import Path

import numpy as np
import scipy

from xxz_tomography.geometry.storage import write_json

from .observables import calculate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def hashes():
    xxz = ROOT / "xxz_tomography"
    geometry = xxz / "geometry"
    files = [
        *sorted(HERE.glob("*.py")),
        xxz / "xxz.py",
        geometry / "entropy.py",
        geometry / "validation.py",
        geometry / "storage.py",
    ]
    return {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def argument():
    return [
        "В момент t=0 поворот Uφ на узле 0 локален для любого разбиения. Спектр каждой ρ_A сохраняется.",
        "Поворот R всех спинов на π вокруг X коммутирует с H. Для невырожденного основного состояния "
        "R|0⟩ отличается от |0⟩ только фазой. Из R Uφ R† = U−φ следует |ψ−φ(t)⟩ ∝ R|ψφ(t)⟩.",
        "R факторизуется по узлам. В любой момент для любого блока энтропии при ±φ совпадают. "
        "Энергии всех связей равны попарно, а средние Sz на каждом узле противоположны.",
        "Uφ = cos(φ/2) I + 2i sin(φ/2) Sz₀. В среднем Uφ† Szᵣ(t) Uφ члены с одним и тремя Sz "
        "исчезают по симметрии R. Остаётся δ⟨Szᵣ(t)⟩ = −sin(φ) χᵣ₀(t), где χᵣ₀ = −i⟨[Szᵣ(t),Sz₀]⟩₀.",
        "Меняется лишь поперечная часть двух связей у источника при t=0. Ток в вещественном |0⟩ "
        "нулевой. Поэтому ΔE = C(1−cos φ), C = −Σ⟨Sx₀ Sxⱼ + Sy₀ Syⱼ⟩₀ по j = ±1. "
        "При C > 0 максимум в этом семействе достигается при φ = π, когда все средние Sz равны нулю.",
    ]


def protocol():
    return {
        "model": "Периодическая цепь спинов 1/2. H = Σⱼ(Sxⱼ Sxⱼ₊₁ + Syⱼ Syⱼ₊₁ + Δ Szⱼ Szⱼ₊₁), J = ℏ = 1.",
        "evolution": "Для каждой фазы отдельно вычислено exp(−iHt) Uφ|0⟩ в пространстве размерности 2ᴸ.",
        "grid": "t от 0 до L/2 включительно, шаг 1/8. Экстремумы даны по узлам сетки.",
        "remote": "Средний Sz на узле r = L/2−2 и изменение энергии связи (r, r+1) относительно E₀/L.",
        "antipodal": "Сначала проверены узел L/2 и связь (L/2−1, L/2). После нулевого сигнала "
        "при L = 12 и Δ = 0 добавлен второй датчик r. Сохранены максимумы для обоих положений.",
        "entropy": "S = −Tr ρ ln ρ в натах для блоков [0, ℓ−1], ℓ от 1 до L/2. Изменения отсчитаны от |0⟩.",
        "control": "full_reference даёт E₀, S и χ. Гамильтониан и редуцирование общие. "
        "Отдельно проверены все узлы, длины блоков и моменты времени с допуском 10⁻⁹.",
    }


def findings(cases):
    return {
        "max_error": max(max(case["max_absolute_errors"].values()) for case in cases),
        "min_peak_spin_plus_remote": min(c["phases"]["plus"]["max_abs_remote_spin"] for c in cases),
        "max_spin_pi_all_sites": max(c["phases"]["pi"]["max_abs_spin_all_sites"] for c in cases),
        "min_peak_bond_change_pi_remote": min(
            c["phases"]["pi"]["max_abs_remote_bond_change"] for c in cases
        ),
        "min_peak_entropy_change_pi": min(
            c["phases"]["pi"]["max_abs_block_entropy_change"] for c in cases
        ),
        "interpretation": "Энергии и энтропии блоков недостаточно для определения знака локального Sz. "
        "При φ = π энергия удалённой связи и энтропия блоков меняются при нулевом среднем Sz.",
        "limits": "Рассмотрены шесть конечных колец, чистое основное состояние и один вид поворота. "
        "Нулевой средний Sz не исключает других откликов. Экстраполяция на бесконечную цепь "
        "или гравитацию не проводилась.",
    }


def main():
    parser = argparse.ArgumentParser(description="Local spin rotation in finite XXZ rings")
    parser.add_argument("--output", type=Path, default=Path("phase_kick/results"))
    folder = parser.parse_args().output
    cases = [calculate(size, delta) for size in (10, 12) for delta in (0.0, 0.5, 0.8)]
    result = {
        "protocol": protocol(),
        "argument": argument(),
        "summary": findings(cases),
        "cases": cases,
        "input_sha256": hashes(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    write_json(folder / "summary.json", result)
    print(f"XXZ phase control, {len(cases)} rings. Maximum error {result['summary']['max_error']:.3g}")


if __name__ == "__main__":
    main()
