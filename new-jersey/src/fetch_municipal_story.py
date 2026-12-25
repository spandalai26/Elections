"""Download official raw inputs for Story 05 ("Inside New Jersey's 564 Towns").

Fetches and preserves unmodified raw files with ``.source.txt`` provenance sidecars:
- Certified NJ Division of Elections municipal PDFs across all 21 counties:
  - 2020 President & 2020 U.S. Senate
  - 2024 President
  - 2025 Governor & 2025 Ballots Cast
  - 2026 U.S. Senate, 2026 Ballots Cast, and 2026 U.S. House (NJ-01 through NJ-12)
- NJGIN official 565-polygon municipal boundaries (Layer 8, shoreline-clipped)
- NJDEP official Electric Utilities Territory Map (Layer 10: PSE&G, JCP&L, ACE, RECO, munis)
- U.S. Census Bureau ACS 2024 5-Year county-subdivision demographics & commuting (all NJ towns)
- NJ Division of Taxation 2025 General & Effective Property Tax Rates + 2026 Average
  Residential Property Tax Statistics PDFs

Run: uv run python -m src.fetch_municipal_story
"""

from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin

from src.clarity import _get

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW_GEO = RAW / "geo"
RAW_ACS = RAW / "acs"
RAW_TAX = RAW / "tax"

NJ_ELECTIONS_BASE = "https://www.nj.gov/state/elections/"
NJ_DOS_PDF_BASE = "https://www.nj.gov/state/elections/assets/pdf/election-results"

NJGIN_GOV_SERVICE = (
    "https://maps.nj.gov/arcgis/rest/services/Framework/Government_Boundaries/MapServer"
)
NJDEP_UTILITIES_SERVICE = (
    "https://mapsdep.nj.gov/arcgis/rest/services/Features/Utilities/MapServer"
)

NJ_MUNIS_GEOJSON = RAW_GEO / "nj_munis_njgin.geojson"
NJ_ELECTRIC_GEOJSON = RAW_GEO / "nj_electric_utilities_njdep.geojson"
ACS_2024_JSON = RAW_ACS / "acs5_2024_nj_cousub.json"
TAX_RATES_2025_PDF = RAW_TAX / "2025taxrates.pdf"
AVG_RES_2025_PDF = RAW_TAX / "2025AvgResStat.pdf"
AVG_RES_2026_PDF = RAW_TAX / "2026AvgResStat.pdf"

COUNTY_SLUGS: tuple[str, ...] = (
    "atlantic",
    "bergen",
    "burlington",
    "camden",
    "capemay",
    "cumberland",
    "essex",
    "gloucester",
    "hudson",
    "hunterdon",
    "mercer",
    "middlesex",
    "monmouth",
    "morris",
    "ocean",
    "passaic",
    "salem",
    "somerset",
    "sussex",
    "union",
    "warren",
)

ACS_VARIABLES: tuple[str, ...] = (
    "NAME",
    "B01003_001E",  # Total population
    "B01002_001E",  # Median age
    "B03002_001E",  # Race/ethnicity total
    "B03002_003E",  # White alone, non-Hispanic
    "B03002_004E",  # Black alone, non-Hispanic
    "B03002_006E",  # Asian alone, non-Hispanic
    "B03002_012E",  # Hispanic or Latino
    "B05002_001E",  # Nativity total
    "B05002_013E",  # Foreign-born
    "B15003_001E",  # Pop 25+
    "B15003_022E",  # Bachelor's degree
    "B15003_023E",  # Master's degree
    "B15003_024E",  # Professional school degree
    "B15003_025E",  # Doctorate degree
    "B19013_001E",  # Median household income
    "B25077_001E",  # Median home value
    "B25064_001E",  # Median gross rent
    "B25003_001E",  # Occupied housing units
    "B25003_002E",  # Owner-occupied housing units
    "B08007_001E",  # Workers 16+ (place of work)
    "B08007_005E",  # Worked outside state of residence
    "B08301_001E",  # Workers 16+ (means of transportation)
    "B08301_010E",  # Public transportation (excluding taxicab)
    "B08301_021E",  # Worked from home
    "B08303_001E",  # Commuters not working at home
    "B08303_012E",  # 60 to 89 minute commute
    "B08303_013E",  # 90+ minute commute
)


def _write_raw(path: Path, data: bytes, url: str, status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    path.write_bytes(data)
    sidecar = path.with_name(path.name + ".source.txt")
    sidecar.write_text(
        f"source: {url}\naccessed: {date.today().isoformat()}\nstatus: {status}\n",
        encoding="utf-8",
    )


def _discover_year_pdf_map(year: int) -> dict[str, str]:
    """Map lowercase PDF filename -> absolute URL from the NJ DOS year page."""
    page_url = f"{NJ_ELECTIONS_BASE}election-information-{year}.shtml"
    html = _get(page_url).decode("utf-8", errors="replace")
    out: dict[str, str] = {}
    for href in re.findall(r'href=["\']([^"\']+\.pdf)["\']', html, flags=re.IGNORECASE):
        full = str(urljoin(page_url, href))
        fname = full.rsplit("/", 1)[-1].lower()
        out[fname] = full
    return out


def _download_pdf_task(
    target: Path, candidates: tuple[str, ...], status: str
) -> tuple[str, str]:
    if target.exists():
        return target.name, "skip"
    last_err: Exception | None = None
    for url in candidates:
        try:
            raw = _get(url)
            if raw[:4] == b"%PDF":
                _write_raw(target, raw, url, status)
                return target.name, f"saved ({len(raw):,} B)"
        except HTTPError as exc:
            last_err = exc
            continue
    raise RuntimeError(
        f"Failed to download {target.name} from {candidates}: {last_err}"
    )


def fetch_njdos_municipal_pdfs() -> None:
    """Download certified municipal election PDFs across all 21 NJ counties."""
    year_links = {yr: _discover_year_pdf_map(yr) for yr in (2020, 2024, 2025, 2026)}
    tasks: list[tuple[Path, tuple[str, ...], str]] = []
    status = "certified (NJ Division of Elections)"

    # (year, filename_template, alternate_templates)
    county_specs: tuple[tuple[int, str], ...] = (
        (2020, "2020-official-general-results-president-{c}.pdf"),
        (2020, "2020-official-general-results-us-senate-{c}.pdf"),
        (2024, "2024-official-general-results-president-{c}.pdf"),
        (2025, "2025-official-general-results-governor-{c}.pdf"),
        (2025, "2025-official-general-result-ballotscast-{c}.pdf"),
        (2026, "2026-official-general-results-us-senate-{c}.pdf"),
        (2026, "2026-official-general-result-ballotscast-{c}.pdf"),
    )

    for yr, tmpl in county_specs:
        for slug in COUNTY_SLUGS:
            fname = tmpl.format(c=slug)
            # Reuse already-downloaded Bergen/Ocean files in data/raw/<year>/ if present
            legacy = RAW / str(yr) / fname
            if legacy.exists():
                continue
            target = RAW / str(yr) / "municipal" / fname
            if target.exists():
                continue
            urls: list[str] = []
            if fname.lower() in year_links[yr]:
                urls.append(year_links[yr][fname.lower()])
            direct = f"{NJ_DOS_PDF_BASE}/{yr}/{fname}"
            if direct not in urls:
                urls.append(direct)
            # Handle occasional singular/plural filename variants on nj.gov
            for alt_fname in (
                fname.replace("-result-", "-results-"),
                fname.replace("-results-", "-result-"),
                fname.replace("capemay", "cape-may"),
            ):
                if alt_fname != fname:
                    if alt_fname.lower() in year_links[yr]:
                        urls.append(year_links[yr][alt_fname.lower()])
                    alt_direct = f"{NJ_DOS_PDF_BASE}/{yr}/{alt_fname}"
                    if alt_direct not in urls:
                        urls.append(alt_direct)
            tasks.append((target, tuple(urls), status))

    # 2026 U.S. House by municipality (12 district PDFs)
    for dnum in range(1, 13):
        fname = f"2026-official-general-results-us-house-district{dnum}.pdf"
        target = RAW / "2026" / "municipal" / fname
        if target.exists():
            continue
        url = year_links[2026].get(fname.lower(), f"{NJ_DOS_PDF_BASE}/2026/{fname}")
        tasks.append((target, (url,), status))

    if not tasks:
        logger.info("all NJ DOS municipal PDFs already present")
        return

    logger.info("downloading %d NJ DOS certified municipal PDFs...", len(tasks))
    saved = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_download_pdf_task, t, u, s) for t, u, s in tasks]
        for fut in as_completed(futs):
            name, msg = fut.result()
            if msg.startswith("saved"):
                saved += 1
            logger.debug("%s: %s", name, msg)
    logger.info("saved %d NJ DOS municipal PDFs", saved)


def fetch_nj_munis_geojson() -> Path:
    """Download statewide NJGIN municipal boundaries (shoreline-clipped Layer 8)."""
    if NJ_MUNIS_GEOJSON.exists():
        logger.info("exists, skipping: %s", NJ_MUNIS_GEOJSON)
        return NJ_MUNIS_GEOJSON

    url = (
        f"{NJGIN_GOV_SERVICE}/8/query"
        "?where=1%3D1"
        "&outFields=MUN,MUN_LABEL,MUN_TYPE,MUN_CODE,COUNTY,CENSUS2010,GNIS,SQ_MILES"
        "&outSR=4326&f=geojson&geometryPrecision=4&maxAllowableOffset=0.0005"
    )
    raw = _get(url)
    parsed = json.loads(raw)
    feats = parsed.get("features", [])
    if len(feats) not in (564, 565):
        raise ValueError(
            f"Expected 564 or 565 NJGIN municipal features, got {len(feats)}"
        )
    _write_raw(
        NJ_MUNIS_GEOJSON,
        raw,
        url,
        "official (New Jersey Office of GIS / NJGIN Government Boundaries Layer 8)",
    )
    logger.info(
        "saved %s (%d features, %d KB)",
        NJ_MUNIS_GEOJSON.name,
        len(feats),
        len(raw) // 1024,
    )
    return NJ_MUNIS_GEOJSON


def fetch_nj_electric_utilities_geojson() -> Path:
    """Download NJDEP Electric Utilities Territory Map (Layer 10)."""
    if NJ_ELECTRIC_GEOJSON.exists():
        logger.info("exists, skipping: %s", NJ_ELECTRIC_GEOJSON)
        return NJ_ELECTRIC_GEOJSON

    url = (
        f"{NJDEP_UTILITIES_SERVICE}/10/query"
        "?where=1%3D1"
        "&outFields=NAME,LABEL,TYPE,PARENT"
        "&outSR=4326&f=geojson&geometryPrecision=4&maxAllowableOffset=0.001"
    )
    raw = _get(url)
    parsed = json.loads(raw)
    feats = parsed.get("features", [])
    if len(feats) < 10:
        raise ValueError(f"Expected NJDEP electric utility polygons, got {len(feats)}")
    _write_raw(
        NJ_ELECTRIC_GEOJSON,
        raw,
        url,
        "official (NJDEP / NJBPU Electric Utilities Territory Map Layer 10)",
    )
    logger.info(
        "saved %s (%d features, %d KB)",
        NJ_ELECTRIC_GEOJSON.name,
        len(feats),
        len(raw) // 1024,
    )
    return NJ_ELECTRIC_GEOJSON


def fetch_acs_2024() -> Path:
    """Download U.S. Census ACS 2024 5-Year county-subdivision data for New Jersey."""
    if ACS_2024_JSON.exists():
        logger.info("exists, skipping: %s", ACS_2024_JSON)
        return ACS_2024_JSON

    api_key = os.environ.get("CENSUS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "CENSUS_API_KEY environment variable is required for Census ACS API"
        )

    vars_str = ",".join(ACS_VARIABLES)
    public_url = (
        "https://api.census.gov/data/2024/acs/acs5"
        f"?get={vars_str}&for=county+subdivision:*&in=state:34+county:*"
    )
    raw = _get(f"{public_url}&key={api_key}")
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) < 564:
        raise ValueError(
            f"Unexpected ACS 2024 response: {len(rows) if isinstance(rows, list) else type(rows)}"
        )
    # Record public URL without embedding the API key in provenance sidecar.
    _write_raw(
        ACS_2024_JSON,
        raw,
        public_url,
        "official (U.S. Census Bureau ACS 2024 5-Year Estimates, NJ county subdivisions)",
    )
    logger.info(
        "saved %s (%d rows, %d KB)", ACS_2024_JSON.name, len(rows) - 1, len(raw) // 1024
    )
    return ACS_2024_JSON


def fetch_nj_tax_pdfs() -> None:
    """Download NJ Division of Taxation property-tax rate & average residential tax PDFs."""
    specs = (
        (
            TAX_RATES_2025_PDF,
            "https://www.nj.gov/treasury/taxation/pdf/lpt/gtr/2025taxrates.pdf",
            "official (NJ Division of Taxation 2025 General and Effective Tax Rates)",
        ),
        (
            AVG_RES_2025_PDF,
            "https://www.nj.gov/treasury/taxation/pdf/lpt/class4/2025AvgResStat.pdf",
            "official (NJ Division of Taxation 2025 Average Residential Property Tax Statistics)",
        ),
        (
            AVG_RES_2026_PDF,
            "https://www.nj.gov/treasury/taxation/pdf/lpt/class4/2026AvgResStat.pdf",
            "official (NJ Division of Taxation 2026 Average Residential Property Tax Statistics)",
        ),
    )
    for target, url, status in specs:
        if target.exists():
            logger.info("exists, skipping: %s", target)
            continue
        raw = _get(url)
        if raw[:4] != b"%PDF":
            raise ValueError(f"Expected PDF from {url}, got {raw[:32]!r}")
        _write_raw(target, raw, url, status)
        logger.info("saved %s (%d KB)", target.name, len(raw) // 1024)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetch_njdos_municipal_pdfs()
    fetch_nj_munis_geojson()
    fetch_nj_electric_utilities_geojson()
    fetch_acs_2024()
    fetch_nj_tax_pdfs()


if __name__ == "__main__":
    main()
