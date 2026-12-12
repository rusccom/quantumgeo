"""Optimize two irregular schedules and check a separate asymptotic construction."""

import argparse
import platform
from pathlib import Path

import numpy as np
import scipy

from geometry_prediction.reporting import digest, table
from xxz_tomography.geometry.storage import write_json

from ..dephasing.argument import reduction
from ..dephasing.run import inputs as prior_inputs
from . import checks, construction, experiment, figure, time_law, transport, verification
from .program import BASE, PLAN


def inputs():
    files = [*BASE.glob("*.py"), BASE / "protocol.json"]
    own = {p.relative_to(BASE.parents[1]).as_posix(): digest(p) for p in sorted(files)}
    return {**prior_inputs(), **own}


def theory():
    return dict(conclusions=time_law.limits(), observables=reduction(),
                arbitrary=transport.sources() + transport.charges() + transport.gain(),
                sweeps=transport.sweeps() + transport.cuts(),
                construction=construction.claim() + construction.geometry() + construction.receiver(),
                paths=construction.leading() + construction.moments() + construction.remainder(),
                amplification=time_law.recursion() + time_law.resources(),
                signal=time_law.front() + time_law.phases(), weak_limit=1 - 2**(-1/5),
                references=["https://dlmf.nist.gov/10.19.E8", "https://dlmf.nist.gov/9.2.E3"])


def benchmark():
    return [
        "В дереве compile_mode для чётного b обозначим набор операций на пути от листа i до "
        "выхода через Aᵢ. Дефазировка умножает связь двух листьев на q за каждую операцию "
        "только на одном пути. Матрица Kᵢⱼ=q^|Aᵢ△Aⱼ| равна b·uniform_tree(b,q) по dephasing/checks.py. "
        "Её диагональ равна 1. Для нормированной моды f получаем Wᵢⱼ=fᵢ Kᵢⱼ fⱼ* и H=f†Kf.",
        "Максимум H равен старшему собственному числу K. Моду можно взять неотрицательной, так "
        "как K поэлементно положительна. У такой моды H=B=S. Рассмотрено заданное дерево, без "
        "оптимизации формы дерева. Выигрыш фиксируется при H−λ_max(K)>10⁻⁷.",
        "В solutions.json записаны обратные программы. Для каждого левого индекса edges и угла θ "
        "из angles используется V=[[cos θ,−sin θ],[sin θ,cos θ]] после обратного шумового канала. "
        "Прямой эксперимент применяет Vᵀ в обратной последовательности, каждый раз перед шумом.",
    ]


def run(folder):
    hashes = inputs()
    controls = checks.small()
    extra = verification.audit()
    rows, runs, solutions = experiment.search_all()
    table(folder / "gains.csv", rows)
    table(folder / "starts.csv", runs)
    write_json(folder / "solutions.json", solutions)
    figure.save(folder / "gains.png", rows)
    if inputs() != hashes:
        raise RuntimeError("Experiment sources changed during calculation")
    names = ("gains.csv", "starts.csv", "solutions.json", "gains.png")
    report = dict(question=PLAN["question"], model=PLAN["base"], scope=PLAN["limits"],
                  search=experiment.summary(rows, runs), benchmark=benchmark(), controls=controls,
                  theory=theory(), cascade=extra, input_sha256=hashes,
                  output_sha256={k: digest(folder / k) for k in names},
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))
    write_json(folder / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("signal_geometry/results/irregular"))
    result = run(parser.parse_args().output)
    print(result["search"])


if __name__ == "__main__":
    main()
