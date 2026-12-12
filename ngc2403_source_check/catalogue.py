"""Public Gaia DR3 astrometry for an independent foreground-star mask."""
import hashlib
import json
from urllib.parse import urlencode
from urllib.request import urlopen

from ngc2403_source_check.download import DATA

ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/sync"
QUERY = """SELECT source_id,ra,dec,ref_epoch,parallax,parallax_error,pmra,pmra_error,pmdec,pmdec_error,phot_g_mean_mag
FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',114.212916667,65.600805556,0.40))
AND phot_g_mean_mag<20 AND (parallax_over_error>5 OR ABS(pmra)/pmra_error>5 OR ABS(pmdec)/pmdec_error>5)"""


def download_catalogue():
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "gaia_foreground.csv"
    if not path.exists():
        url = ENDPOINT + "?" + urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": QUERY})
        with urlopen(url, timeout=90) as response:
            content = response.read()
        if not content.startswith(b"source_id"):
            raise ValueError(content[:300])
        path.write_bytes(content)
    record = {"endpoint": ENDPOINT, "query": QUERY, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (DATA / "gaia_query.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    print(download_catalogue())
