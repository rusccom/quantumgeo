"""Extract selected pages from a user-supplied MUSE-DARK III PDF."""
import sys
from pathlib import Path
from pypdf import PdfReader


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        raise SystemExit("usage: python read_musedark.py PAPER.pdf [page ...]")
    pdf = Path(sys.argv[1])
    r = PdfReader(pdf)
    pages = sys.argv[2:] or ["0"]
    print("total pages:", len(r.pages))
    for p in pages:
        i = int(p)
        print(f"\n===== PAGE {i} =====")
        print(r.pages[i].extract_text())


if __name__ == "__main__":
    main()
