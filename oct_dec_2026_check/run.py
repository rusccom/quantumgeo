"""Run all five Oct-Dec 2026 mathematical proof audits and persist summary.json."""
import json
from pathlib import Path

from oct_dec_2026_check.cat0_modular_check import run_cat0_and_modular_audit
from oct_dec_2026_check.holographic_cone_check import run_holographic_cone_audit
from oct_dec_2026_check.horizon_algebra_check import run_horizon_algebra_audit
from oct_dec_2026_check.iris_check import run_iris_audit
from oct_dec_2026_check.mixed_mond_check import run_mixed_mond_audit
from oct_dec_2026_check.near_inclusion_check import run_near_inclusion_audit

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def build_summary():
    return {
        "audit_date": "2026-12-10",
        "window_covered": "2026-10-01 to 2026-12-10",
        "iris_von_neumann": run_iris_audit(),
        "near_inclusions_obstruction": run_near_inclusion_audit(),
        "holographic_cone_uv_divergence": run_holographic_cone_audit(),
        "cat0_and_nonlocal_modular": run_cat0_and_modular_audit(),
        "horizon_type_ii_and_null_cone": run_horizon_algebra_audit(),
        "mixed_mond_gravity_inertia": run_mixed_mond_audit(),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = build_summary()
    out_path = RESULTS_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Oct-Dec 2026 mathematical audit to {out_path}")


if __name__ == "__main__":
    main()
