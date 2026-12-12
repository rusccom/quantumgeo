"""Validation suite: asserts every headline number of the paper.
Run:  python tests/test_reproduce.py   (or pytest tests/)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import run_rar
import run_clusters


def test_pipeline_reproduces_mcgaugh2016():
    r = run_rar.compute()
    assert 140 <= r["n_gal"] <= 160, r["n_gal"]
    assert 2500 <= r["n_pts"] <= 2800, r["n_pts"]
    assert abs(r["A_mcgaugh"] - 1.17e-10) < 0.08e-10   # published: 1.20e-10
    assert 0.125 < r["rms_mcgaugh"] < 0.140            # published: ~0.13 dex


def test_dt_form_matches_data():
    r = run_rar.compute()
    assert abs(r["A_dt"] - 7.43e-11) < 0.4e-11
    assert 0.128 < r["rms_dt"] < 0.140
    assert r["rms_dt"] - r["rms_mcgaugh"] < 0.004      # close raw RMS only
    assert r["rms_t"] - r["rms_dt"] < 0.005            # no unique sqrt form


def test_carnot_form_disfavoured():
    r = run_rar.compute()
    assert r["rms_carnot"] > r["rms_dt"] + 0.008


def test_cluster_diagnostic_exposes_unphysical_profile():
    c = run_clusters.main()
    assert 1.8 < c["mult500_3e14"] < 2.6
    assert not c["profile_physical"]
    assert c["mass_drop"] > 0.2


if __name__ == "__main__":
    for fn in (test_pipeline_reproduces_mcgaugh2016, test_dt_form_matches_data,
               test_carnot_form_disfavoured,
               test_cluster_diagnostic_exposes_unphysical_profile):
        fn()
        print(f"PASS {fn.__name__}")
    print("all tests passed")
