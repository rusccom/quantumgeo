"""Locate fitted acceleration-scale values in the Mistele 2024 PDF."""
import re
import sys
from pathlib import Path

from pypdf import PdfReader


def matching_snippets(page, pattern):
    text = (page.extract_text() or "").replace("\n", " ")
    scale = re.compile(r"10\s*[-−]\s*1[01]|\d\.\d+\s*[×x]")
    for match in pattern.finditer(text):
        snippet = match.group(0)
        if scale.search(snippet):
            yield snippet[:300]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pdf = Path(__file__).resolve().parent / "mistele2024.pdf"
    reader = PdfReader(pdf)
    pattern = re.compile(r".{140}(g†|gdag|a0|a 0|RAR fit|acceleration scale).{120}")
    hits = 0
    for index, page in enumerate(reader.pages):
        for snippet in matching_snippets(page, pattern):
            print(f"--- p{index}:", snippet, "\n")
            hits += 1
            if hits >= 12:
                return


if __name__ == "__main__":
    main()
