"""Download Ocean County historical official files (2020, 2024, 2025) and 2026 precinct map.

Preserves unmodified raw bytes and writes ``.source.txt`` provenance sidecars
for every downloaded file.

Run: uv run python -m src.fetch_ocean
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

from src.clarity import BASE, _get

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

NJ_DOS_BASE = "https://www.nj.gov/state/elections/assets/pdf/election-results"

NJ_DOS_OCEAN_PDFS: tuple[tuple[int, str], ...] = (
    (2025, "2025-official-general-results-governor-ocean.pdf"),
    (2024, "2024-official-general-results-president-ocean.pdf"),
    (2024, "2024-official-general-results-us-senate-ocean.pdf"),
)

OCEAN_2020_EID = 106715
OCEAN_2026_EID = 127556
OCEAN_2026_VER = "387270"
OCEAN_2026_MAP_FILE = "2d45b49c-c12e-46e3-a804-c8a0a1927eb2.json"


def _write_raw(path: Path, data: bytes, url: str, status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        logger.info("exists, skipping: %s", path)
        return
    path.write_bytes(data)
    sidecar = path.with_name(path.name + ".source.txt")
    sidecar.write_text(
        f"source: {url}\naccessed: {date.today().isoformat()}\nstatus: {status}\n"
    )
    logger.info("saved %s (%d bytes)", path.name, len(data))


def fetch_nj_dos_ocean_pdfs() -> None:
    for year, fname in NJ_DOS_OCEAN_PDFS:
        url = f"{NJ_DOS_BASE}/{year}/{fname}"
        target = RAW / str(year) / fname
        if target.exists():
            logger.info("exists, skipping: %s", target)
            continue
        raw = _get(url)
        _write_raw(target, raw, url, "certified (NJ Division of Elections)")


def fetch_ocean_2020_clarity() -> None:
    base = f"{BASE}/Ocean/{OCEAN_2020_EID}"
    ver = _get(f"{base}/current_ver.txt").decode().strip()
    out_dir = RAW / "2020" / "clarity"
    stem = f"ocean_{OCEAN_2020_EID}_v{ver}"

    settings_url = f"{base}/{ver}/json/en/electionsettings.json"
    settings_path = out_dir / f"{stem}_electionsettings.json"
    if settings_path.exists():
        settings: dict[str, Any] = json.loads(settings_path.read_text())
    else:
        settings_bytes = _get(settings_url)
        settings = json.loads(settings_bytes)
        updated = settings.get("websiteupdatedat")
        status = "certified (Ocean County Clarity ENR)"
        if isinstance(updated, str) and updated:
            status += f"; websiteupdatedat: {updated}"
        _write_raw(settings_path, settings_bytes, settings_url, status)

    updated = settings.get("websiteupdatedat")
    status = "certified (Ocean County Clarity ENR)"
    if isinstance(updated, str) and updated:
        status += f"; websiteupdatedat: {updated}"

    for endpoint, suffix in (
        (f"{base}/{ver}/json/en/summary.json", "summary.json"),
        (f"{base}/{ver}/json/ALL.json", "all.json"),
    ):
        target = out_dir / f"{stem}_{suffix}"
        if target.exists():
            logger.info("exists, skipping: %s", target)
            continue
        raw = _get(endpoint)
        json.loads(raw)
        _write_raw(target, raw, endpoint, status)


def fetch_ocean_2026_map() -> None:
    out_dir = RAW / "2026" / "clarity"
    target = out_dir / f"ocean_{OCEAN_2026_EID}_v{OCEAN_2026_VER}_precincts_map.json"
    if target.exists():
        logger.info("exists, skipping: %s", target)
        return
    base = f"{BASE}/Ocean/{OCEAN_2026_EID}/{OCEAN_2026_VER}"
    candidates = (
        f"{base}/json/{OCEAN_2026_MAP_FILE}",
        f"{base}/json/en/{OCEAN_2026_MAP_FILE}",
        f"{base}/json/shapes/{OCEAN_2026_MAP_FILE}",
        f"{base}/maps/{OCEAN_2026_MAP_FILE}",
    )
    for url in candidates:
        try:
            raw = _get(url)
            json.loads(raw)
        except (HTTPError, ValueError) as exc:
            logger.info("map candidate failed (%s): %s", exc, url)
            continue
        _write_raw(
            target,
            raw,
            url,
            "unofficial (Ocean County Clerk Clarity ENR precinct geometry)",
        )
        return
    raise RuntimeError("Could not locate Ocean County Clarity precinct map JSON")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetch_nj_dos_ocean_pdfs()
    fetch_ocean_2020_clarity()
    fetch_ocean_2026_map()


if __name__ == "__main__":
    main()
