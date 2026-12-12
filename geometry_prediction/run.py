"""Run the frozen near-to-far comparison on new even rings."""

import argparse
from pathlib import Path

import numpy as np

from .dispersion import frequency_control
from .measurements import PLAN, observe, reference_errors
from .prediction import compare
from .reporting import save
from .thresholds import exceptions, short_window


def ring_case(size):
    sample = observe(size)
    entropy, timing, profiles = compare(size, sample)
    primary = next(row for row in timing if row["primary"])
    opposite = sample["point_chi"][:, -1]
    diagnostic = dict(size=size, max_total_spin_response=sample["spin_error"],
                      point_antipode_peak=float(np.max(abs(opposite))),
                      bond_antipode_peak=float(np.max(abs(sample["bond"][:, -1]))))
    print(f"L={size} S={entropy['winner']} t={primary['winner']}", flush=True)
    return dict(entropy=entropy, timing=timing, profiles=profiles, short_window=short_window(size, sample),
                exceptions=exceptions(size, sample, timing),
                diagnostics=diagnostic, frequency=frequency_control(size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("geometry_prediction/results"))
    folder = parser.parse_args().output
    controls = [reference_errors(size) for size in (10, 12)]
    cases = [ring_case(size) for size in PLAN["sizes"]]
    report = save(folder, controls, cases)
    print("All primary predictions support the hypothesis:", report["hypothesis_supported_on_all_sizes"])
    print(folder / "summary.json")


if __name__ == "__main__":
    main()
