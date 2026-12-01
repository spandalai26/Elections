"""Download county results from Clarity ENR (results.enr.clarityelections.com).

Most NJ county clerks publish election results through Clarity ENR. Each
county election has a numeric ID; the current data version is in
``current_ver.txt`` and the contest summary is ``<ver>/json/en/summary.json``.

Run: uv run python -m src.clarity  (downloads every county listed in CLARITY_2026)
"""

from __future__ import annotations

import gzip
import json
import logging
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

from src.counties import COUNTY_FIPS

logger = logging.getLogger(__name__)

BASE = "https://results.enr.clarityelections.com/NJ"
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "2026" / "clarity"

# County -> (Clarity site name, election ID) for the 2026-11-03 general election.
# Each ID was taken from the county clerk / board of elections website.
CLARITY_2026: dict[str, tuple[str, int]] = {
    "ATLANTIC": ("Atlantic", 127487),
    "BURLINGTON": ("Burlington", 127582),
    "CAPE MAY": ("Cape_May", 127585),
    "CUMBERLAND": ("Cumberland", 127562),
    "ESSEX": ("Essex", 127486),
    "GLOUCESTER": ("Gloucester", 127298),
    "HUDSON": ("Hudson", 127495),
    "MERCER": ("Mercer", 127554),
    "MIDDLESEX": ("Middlesex", 127580),
    "MONMOUTH": ("Monmouth", 127586),
    "MORRIS": ("Morris", 127576),
    "OCEAN": ("Ocean", 127556),
    "PASSAIC": ("Passaic", 127401),
    "SOMERSET": ("Somerset", 127569),
}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data: bytes = resp.read()
    # Some Clarity files are served gzip-compressed without a Content-Encoding header.
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data


def election_base(site: str, election_id: int) -> str:
    return f"{BASE}/{site}/{election_id}"


def fetch_raw(site: str, election_id: int) -> tuple[str, bytes, bytes]:
    """Return (version, raw summary bytes, raw electionsettings bytes) for one county."""
    base = election_base(site, election_id)
    ver = _get(f"{base}/current_ver.txt").decode().strip()
    summary_bytes = _get(f"{base}/{ver}/json/en/summary.json")
    settings_bytes = _get(f"{base}/{ver}/json/en/electionsettings.json")
    return ver, summary_bytes, settings_bytes


def fetch_summary(
    site: str, election_id: int
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Return (version, summary contests, election settings) for one county election."""
    ver, summary_bytes, settings_bytes = fetch_raw(site, election_id)
    summary: list[dict[str, Any]] = json.loads(summary_bytes)
    settings: dict[str, Any] = json.loads(settings_bytes)
    return ver, summary, settings


def _source_text(url: str, accessed: str, updated: str | None) -> str:
    detail = "county clerk / board of elections Clarity ENR"
    if updated:
        detail += f"; websiteupdatedat: {updated}"
    return f"source: {url}\naccessed: {accessed}\nstatus: unofficial ({detail})\n"


def download(county: str, site: str, election_id: int, out_dir: Path = OUT_DIR) -> Path:
    if county not in COUNTY_FIPS:
        raise ValueError(f"unknown county {county}")
    base = election_base(site, election_id)
    ver = _get(f"{base}/current_ver.txt").decode().strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{county.lower().replace(' ', '')}_{election_id}_v{ver}"
    summary_path = out_dir / f"{stem}_summary.json"
    settings_path = out_dir / f"{stem}_electionsettings.json"
    if summary_path.exists() and settings_path.exists():
        logger.info("%s: %s already exists; skipping", county, summary_path.name)
        return summary_path

    summary_url = f"{base}/{ver}/json/en/summary.json"
    settings_url = f"{base}/{ver}/json/en/electionsettings.json"
    summary_bytes = _get(summary_url)
    settings_bytes = _get(settings_url)
    # Validate JSON before writing unmodified raw bytes.
    json.loads(summary_bytes)
    settings: dict[str, Any] = json.loads(settings_bytes)
    updated = settings.get("websiteupdatedat")
    updated_str = str(updated) if isinstance(updated, str) and updated else None
    accessed = date.today().isoformat()

    if not summary_path.exists():
        summary_path.write_bytes(summary_bytes)
        (out_dir / f"{summary_path.name}.source.txt").write_text(
            _source_text(summary_url, accessed, updated_str)
        )
    if not settings_path.exists():
        settings_path.write_bytes(settings_bytes)
        (out_dir / f"{settings_path.name}.source.txt").write_text(
            _source_text(settings_url, accessed, updated_str)
        )
    logger.info("%s: saved %s", county, summary_path.name)
    return summary_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for county, (site, eid) in CLARITY_2026.items():
        download(county, site, eid)


if __name__ == "__main__":
    main()
