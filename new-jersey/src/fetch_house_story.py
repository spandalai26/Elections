"""Download official historical U.S. House baselines, Bergen municipal baselines, and GeoJSON boundaries.

Fetches and preserves unmodified raw files with ``.source.txt`` provenance sidecars:
- 2022 and 2024 NJ Division of Elections certified U.S. House results PDFs
  (same post-2021 redistricting map as 2026, enabling 2022 -> 2024 -> 2026 CD swings)
- 2024 President, 2024 U.S. Senate, and 2025 Governor certified Bergen County
  municipal PDFs from NJ Division of Elections
- 119th Congress New Jersey Congressional District boundaries (12 districts)
  from U.S. Census TIGERweb
- Bergen County 70-municipality shoreline-clipped boundaries from NJGIN

Run: uv run python -m src.fetch_house_story
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urljoin

from src.clarity import _get

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW_GEO = RAW / "geo"

NJ_ELECTIONS_BASE = "https://www.nj.gov/state/elections/"
NJ_DOS_PDF_BASE = "https://www.nj.gov/state/elections/assets/pdf/election-results"

NJ_DOS_BERGEN_PDFS: tuple[tuple[int, str], ...] = (
    (2025, "2025-official-general-results-governor-bergen.pdf"),
    (2024, "2024-official-general-results-president-bergen.pdf"),
    (2024, "2024-official-general-results-us-senate-bergen.pdf"),
)

TIGERWEB_LEG_SERVICE = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Legislative/MapServer"
NJGIN_GOV_SERVICE = (
    "https://maps.nj.gov/arcgis/rest/services/Framework/Government_Boundaries/MapServer"
)

NJ_CDS_GEOJSON = RAW_GEO / "nj_cds_119_tigerweb.geojson"
BERGEN_MUNIS_GEOJSON = RAW_GEO / "bergen_munis_njgin.geojson"


def _write_raw(path: Path, data: bytes, url: str, status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        logger.info("exists, skipping: %s", path)
        return
    path.write_bytes(data)
    sidecar = path.with_name(path.name + ".source.txt")
    sidecar.write_text(
        f"source: {url}\naccessed: {date.today().isoformat()}\nstatus: {status}\n",
        encoding="utf-8",
    )
    logger.info("saved %s (%d bytes)", path.name, len(data))


def _discover_house_pdf_url(year: int) -> str:
    """Find the certified statewide U.S. House results PDF URL on the NJ DOS year page."""
    # Check direct candidate filenames first before scraping the HTML index page.
    direct_candidates = (
        f"{NJ_DOS_PDF_BASE}/{year}/{year}-official-general-results-house.pdf",
        f"{NJ_DOS_PDF_BASE}/{year}/{year}-official-general-results-us-house.pdf",
        f"{NJ_DOS_PDF_BASE}/{year}/{year}-official-general-results-house-of-representatives.pdf",
    )
    for url in direct_candidates:
        try:
            data = _get(url)
            if data[:4] == b"%PDF":
                return url
        except HTTPError:
            continue

    page_url = f"{NJ_ELECTIONS_BASE}election-information-{year}.shtml"
    html = _get(page_url).decode("utf-8", errors="replace")
    hrefs = re.findall(r'href=["\']([^"\']+\.pdf)["\']', html, flags=re.IGNORECASE)
    for href in hrefs:
        lower = href.lower()
        if (
            "general" in lower
            and "house" in lower
            and "special" not in lower
            and not re.search(r"-[a-z]+\.pdf$", lower.split("house", 1)[-1])
        ):
            return str(urljoin(page_url, href))
    # Fallback: any general + house PDF without a county suffix
    for href in hrefs:
        lower = href.lower()
        if "general" in lower and "house" in lower and "special" not in lower:
            return str(urljoin(page_url, href))
    raise RuntimeError(
        f"Could not find {year} certified U.S. House PDF on {page_url}; "
        f"saw {len(hrefs)} PDF links"
    )


def fetch_nj_dos_house_pdfs() -> None:
    """Download certified 2022, 2024, and 2026 statewide U.S. House results PDFs."""
    for year, fname in (
        (2022, "2022-official-general-results-house.pdf"),
        (2024, "2024-official-general-results-house.pdf"),
        (2026, "2026-official-general-results-us-house.pdf"),
    ):
        target = RAW / str(year) / fname
        if target.exists():
            logger.info("exists, skipping: %s", target)
            continue
        url = _discover_house_pdf_url(year)
        raw = _get(url)
        if raw[:4] != b"%PDF":
            raise ValueError(f"Expected PDF from {url}, got {raw[:32]!r}")
        _write_raw(target, raw, url, "certified (NJ Division of Elections)")


def fetch_nj_dos_bergen_pdfs() -> None:
    """Download certified 2024/2025 Bergen County municipal PDFs."""
    for year, fname in NJ_DOS_BERGEN_PDFS:
        target = RAW / str(year) / fname
        if target.exists():
            logger.info("exists, skipping: %s", target)
            continue
        url = f"{NJ_DOS_PDF_BASE}/{year}/{fname}"
        raw = _get(url)
        if raw[:4] != b"%PDF":
            raise ValueError(f"Expected PDF from {url}, got {raw[:32]!r}")
        _write_raw(target, raw, url, "certified (NJ Division of Elections)")


def fetch_nj_cds_geojson() -> Path:
    """Download the 12 NJ Congressional District boundaries (119th Congress) from Census TIGERweb."""
    if NJ_CDS_GEOJSON.exists():
        logger.info("exists, skipping: %s", NJ_CDS_GEOJSON)
        return NJ_CDS_GEOJSON

    meta: dict[str, Any] = json.loads(_get(f"{TIGERWEB_LEG_SERVICE}?f=json"))
    layer_id: int | None = None
    for layer in meta.get("layers", []):
        name = str(layer.get("name", ""))
        if "119th Congressional Districts" in name and "Label" not in name:
            layer_id = int(layer["id"])
            break
    if layer_id is None:
        for layer in meta.get("layers", []):
            name = str(layer.get("name", ""))
            if "Congressional Districts" in name and "Label" not in name:
                layer_id = int(layer["id"])
                break
    if layer_id is None:
        raise RuntimeError(
            f"No Congressional Districts layer found in {TIGERWEB_LEG_SERVICE}"
        )

    url = (
        f"{TIGERWEB_LEG_SERVICE}/{layer_id}/query"
        "?where=STATE%3D%2734%27"
        "&outFields=STATE,CD119,BASENAME,NAME,GEOID,CENTLAT,CENTLON"
        "&outSR=4326&f=geojson&geometryPrecision=4&maxAllowableOffset=0.001"
    )
    try:
        raw = _get(url)
    except HTTPError:
        url = (
            f"{TIGERWEB_LEG_SERVICE}/{layer_id}/query"
            "?where=STATE%3D%2734%27"
            "&outFields=*"
            "&outSR=4326&f=geojson&geometryPrecision=4&maxAllowableOffset=0.001"
        )
        raw = _get(url)

    parsed = json.loads(raw)
    features = parsed.get("features", [])
    if len(features) != 12:
        raise ValueError(f"Expected 12 NJ congressional districts, got {len(features)}")

    _write_raw(
        NJ_CDS_GEOJSON,
        raw,
        url,
        "official (U.S. Census Bureau TIGERweb 119th Congressional Districts)",
    )
    return NJ_CDS_GEOJSON


def fetch_bergen_munis_geojson() -> Path:
    """Download official Bergen County 70-municipality boundary GeoJSON from NJGIN."""
    if BERGEN_MUNIS_GEOJSON.exists():
        logger.info("exists, skipping: %s", BERGEN_MUNIS_GEOJSON)
        return BERGEN_MUNIS_GEOJSON

    # Layer 8 is Municipalities Clipped Coast; fall back to Layer 2 if needed.
    for layer_id in (8, 2):
        url = (
            f"{NJGIN_GOV_SERVICE}/{layer_id}/query"
            "?where=COUNTY%3D%27BERGEN%27"
            "&outFields=MUN,MUN_LABEL,MUN_CODE,COUNTY,GNIS"
            "&outSR=4326&f=geojson&geometryPrecision=4&maxAllowableOffset=0.0004"
        )
        try:
            raw = _get(url)
            parsed = json.loads(raw)
        except (HTTPError, ValueError) as exc:
            logger.info("NJGIN layer %d failed (%s)", layer_id, exc)
            continue
        features = parsed.get("features", [])
        if len(features) == 70:
            _write_raw(
                BERGEN_MUNIS_GEOJSON,
                raw,
                url,
                "official (New Jersey Office of GIS / NJGIN Government Boundaries)",
            )
            return BERGEN_MUNIS_GEOJSON
        logger.info("NJGIN layer %d returned %d features", layer_id, len(features))

    raise RuntimeError("Could not download 70 Bergen County municipalities from NJGIN")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetch_nj_dos_house_pdfs()
    fetch_nj_dos_bergen_pdfs()
    fetch_nj_cds_geojson()
    fetch_bergen_munis_geojson()


if __name__ == "__main__":
    main()
