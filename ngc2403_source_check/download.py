"""Public SINGS images retained verbatim with SHA256 provenance."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).parent / "data"
BASE = "https://irsa.ipac.caltech.edu/data/SPITZER/SINGS/galaxies/ngc2403/IRAC/"
NAMES = ("ngc2403_v7.phot.1.fits", "ngc2403_v7.phot.1_wt.fits", "ngc2403_v7.phot.4.fits")


def fetch(name):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / name
    if not path.exists():
        with urlopen(BASE + name, timeout=90) as response, path.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
    return {"file": name, "url": BASE + name, "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def download():
    with ThreadPoolExecutor(max_workers=3) as executor:
        records = list(executor.map(fetch, NAMES))
    (DATA / "provenance.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    print(json.dumps(download(), indent=2))
