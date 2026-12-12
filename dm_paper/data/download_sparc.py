"""Download the SPARC tables (Lelli, McGaugh & Schombert 2016) and verify checksums.
SPARC data: http://astroweb.cwru.edu/SPARC/ (publicly available; cite the paper)."""
import hashlib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "MassModels_Lelli2016c.mrt":
        ("https://astroweb.cwru.edu/SPARC/MassModels_Lelli2016c.mrt",
         "9108994b12cc401b94a1768beca61c53ec354779385c9c9cc571049f3043244c"),
    "SPARC_Lelli2016c.mrt":
        ("https://astroweb.cwru.edu/SPARC/SPARC_Lelli2016c.mrt",
         "5aa0501f6b0d881fa579030e315e7b5b6ef561a5bd3a07472f9929c7e5728243"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for name, (url, want) in FILES.items():
        path = HERE / name
        if not path.exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, path)
        got = sha256(path)
        status = "OK" if got == want else f"CHECKSUM MISMATCH (got {got})"
        print(f"{name}: {status}")


if __name__ == "__main__":
    main()
