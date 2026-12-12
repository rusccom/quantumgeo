"""Reproduce every number and figure in the paper with one command."""
import run_rar
import run_btfr
import run_clusters
import figures


def main():
    print("=" * 60, "\n[1/4] RAR fits (Sec. 3)")
    run_rar.main()
    print("=" * 60, "\n[2/4] bTFR sample-level diagnostic (Sec. 5)")
    run_btfr.main()
    print("=" * 60, "\n[3/4] Cluster consistency check (Sec. 6)")
    run_clusters.main()
    print("=" * 60, "\n[4/4] Figures")
    figures.main()


if __name__ == "__main__":
    main()
