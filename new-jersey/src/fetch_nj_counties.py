"""Download official New Jersey 21-county boundary GeoJSON from NJGIN.

Preserves unmodified raw GeoJSON bytes under ``data/raw/geo/`` and writes a
``.source.txt`` provenance sidecar.

Run: uv run python -m src.fetch_nj_counties
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

from src.clarity import _get

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW_GEO = ROOT / "data" / "raw" / "geo"

NJGIN_COUNTIES_URL = (
    "https://maps.nj.gov/arcgis/rest/services/Framework/Government_Boundaries/"
    "MapServer/1/query?where=1%3D1&outFields=COUNTY,FIPSSTCO,COUNTY_LABEL"
    "&outSR=4326&f=geojson&geometryPrecision=4&maxAllowableOffset=0.001"
)
NJGIN_COUNTIES_PATH = RAW_GEO / "nj_counties_njgin.geojson"


def fetch_nj_counties() -> Path:
    """Download the official NJGIN 21-county boundary GeoJSON if not already cached."""
    RAW_GEO.mkdir(parents=True, exist_ok=True)
    if NJGIN_COUNTIES_PATH.exists():
        logger.info("exists, skipping: %s", NJGIN_COUNTIES_PATH)
        return NJGIN_COUNTIES_PATH

    raw = _get(NJGIN_COUNTIES_URL)
    parsed = json.loads(raw)
    features = parsed.get("features", [])
    if len(features) != 21:
        raise ValueError(f"Expected 21 NJ county features, got {len(features)}")

    NJGIN_COUNTIES_PATH.write_bytes(raw)
    sidecar = NJGIN_COUNTIES_PATH.with_name(NJGIN_COUNTIES_PATH.name + ".source.txt")
    sidecar.write_text(
        f"source: {NJGIN_COUNTIES_URL}\n"
        f"accessed: {date.today().isoformat()}\n"
        f"status: official (New Jersey Office of GIS / NJGIN Government Boundaries)\n",
        encoding="utf-8",
    )
    logger.info(
        "saved %s (%d features, %d bytes)",
        NJGIN_COUNTIES_PATH.name,
        len(features),
        len(raw),
    )
    return NJGIN_COUNTIES_PATH


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetch_nj_counties()


if __name__ == "__main__":
    main()
