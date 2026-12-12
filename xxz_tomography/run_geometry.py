import argparse

from xxz_tomography.geometry.reporting import report
from xxz_tomography.geometry.settings import cases
from xxz_tomography.geometry.storage import calculate


def main():
    parser = argparse.ArgumentParser(description="Entanglement and propagation on XXZ rings")
    parser.add_argument("--from-saved", action="store_true", help="Read the computed raw time series")
    arguments = parser.parse_args()
    if not arguments.from_saved:
        for size, delta in cases():
            calculate(size, delta)
    report()


if __name__ == "__main__":
    main()
