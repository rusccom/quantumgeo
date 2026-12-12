"""Novelty scan: search competitor PDFs for our key elements."""
import re
import sys
from pathlib import Path

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent

KEYS = {
    "deser_levin": r"Deser|Levin|Narnhofer",
    "sqrt_formula": r"a2\s*\+\s*H2|a\^?2\s*\+\s*.{0,12}H\^?2|4H2|a2\+",
    "delta_T": r"\bexcess\b.{0,40}temperat|temperat.{0,40}\bexcess\b|subtract.{0,50}Gibbons",
    "sparc": r"SPARC|rotation curve fit|radial acceleration relation|RAR\b",
    "a0_evolution": r"a0\s*\(\s*z\s*\)|redshift.{0,60}a0|a0.{0,60}redshift|evolv.{0,40}a0",
    "wedge": r"Rindler wedge.{0,80}(fit|size|horizon)|c2/a|wedge.{0,60}cosmolog",
    "tully_dilution": r"Tully.{0,200}(finite radius|measured radius|aperture)",
    "closed_form": r"g2\s*bar\s*\+\s*2|gbar2\s*\+|\bsqrt\(g",
}


def scan(path):
    txt = ""
    try:
        for p in PdfReader(path).pages:
            txt += (p.extract_text() or "").replace("\n", " ")
    except Exception as e:
        return {"ERROR": str(e)}
    txt = re.sub(r"\s+", " ", txt)
    out = {}
    for name, pat in KEYS.items():
        m = re.search(pat, txt, re.I)
        out[name] = (m.group(0)[:60] if m else None)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for f in ("smolin2017.pdf", "sheykhi2025.pdf", "luo2026.pdf", "hmn2012.pdf"):
        print(f"=== {f}")
        for k, v in scan(HERE / f).items():
            print(f"  {k:14}: {'-' if v is None else 'HIT: ' + v}")


if __name__ == "__main__":
    main()
