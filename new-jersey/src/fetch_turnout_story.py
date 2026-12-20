"""Download official NJ voter registration, voter turnout, and 2026 Clarity vote-method files.

Preserves unmodified raw bytes with ``.source.txt`` provenance sidecars:
- NJ Division of Elections Statewide Voter Registration by County & Party (Nov 2021, 2024, 2025, 2026)
- NJ Division of Elections Official General Election Voter Turnout by County (2020, 2021, 2024, 2025)
- 2026 Clarity ENR summary/turnout JSONs (``sum.json``) and vote-type JSONs (``details.json`` / ``ALL.json``)
  for all 14 Clarity counties

Run: uv run python -m src.fetch_turnout_story
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin

from src.clarity import BASE as CLARITY_BASE
from src.clarity import CLARITY_2026, _get

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REG_DIR = RAW / "registration"
TURNOUT_DIR = RAW / "turnout"
CLARITY_DIR = RAW / "2026" / "clarity"

NJ_ELECTIONS_BASE = "https://www.nj.gov/state/elections/"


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


def _discover_reg_pages() -> list[str]:
    """Find NJ DOS voter registration statistics pages from the main elections portal."""
    found: list[str] = []
    seed_urls = (
        f"{NJ_ELECTIONS_BASE}election-information-svrs.shtml",
        f"{NJ_ELECTIONS_BASE}voter-registration-statistics.shtml",
        f"{NJ_ELECTIONS_BASE}election-information-archive.shtml",
        f"{NJ_ELECTIONS_BASE}index.shtml",
    )
    for seed in seed_urls:
        try:
            html = _get(seed).decode("utf-8", errors="replace")
        except HTTPError:
            continue
        found.append(seed)
        for href in re.findall(
            r'href=["\']([^"\']+\.shtml)["\']', html, flags=re.IGNORECASE
        ):
            low = href.lower()
            if "svrs" in low or "registration" in low or "stat" in low:
                u = urljoin(seed, href)
                if u not in found and "nj.gov/state/elections/" in u:
                    found.append(u)
    return found


def fetch_registration_pdfs() -> None:
    """Download November county party-registration PDFs for 2021, 2024, 2025, and 2026."""
    # Direct known SVRS URL patterns first (fast and reliable)
    direct_by_year: dict[int, tuple[str, ...]] = {
        2026: (
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2026/2026-11-03-voter-registration-by-county.pdf",
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2026/2026-11-01-voter-registration-by-county.pdf",
        ),
        2025: (
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2025/2025-11-04-voter-registration-by-county.pdf",
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2025/2025-11-01-voter-registration-by-county.pdf",
        ),
        2024: (
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2024/2024-11-05-voter-registration-by-county.pdf",
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2024/2024-11-01-voter-registration-by-county.pdf",
        ),
        2021: (
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2021/2021-11-02-voter-registration-by-county.pdf",
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2021/2021-11-01-voter-registration-by-county.pdf",
            f"{NJ_ELECTIONS_BASE}assets/pdf/svrs-reports/2021/2021-11-voter-registration-by-county.pdf",
        ),
    }

    missing_years: list[int] = []
    for year, urls in direct_by_year.items():
        target = REG_DIR / f"{year}-11-voter-registration-by-county.pdf"
        if target.exists():
            logger.info("exists, skipping: %s", target)
            continue
        saved = False
        for url in urls:
            try:
                raw = _get(url)
                if raw[:4] == b"%PDF":
                    _write_raw(
                        target,
                        raw,
                        url,
                        "official (NJ Division of Elections SVRS Registration Report)",
                    )
                    saved = True
                    break
            except HTTPError:
                continue
        if not saved:
            missing_years.append(year)

    if not missing_years:
        return

    # Discover archive pages for any missing years
    all_links: list[str] = []
    for page_url in _discover_reg_pages():
        try:
            html = _get(page_url).decode("utf-8", errors="replace")
        except HTTPError:
            continue
        for href in re.findall(
            r'href=["\']([^"\']+\.pdf)["\']', html, flags=re.IGNORECASE
        ):
            u = urljoin(page_url, href)
            if u not in all_links:
                all_links.append(u)

    for year in missing_years:
        target = REG_DIR / f"{year}-11-voter-registration-by-county.pdf"
        matches = [
            u
            for u in all_links
            if str(year) in u
            and "county" in u.lower()
            and ("11" in u or "nov" in u.lower())
            and "registration" in u.lower()
        ]
        saved = False
        for url in sorted(matches, reverse=True):
            try:
                raw = _get(url)
                if raw[:4] == b"%PDF":
                    _write_raw(
                        target,
                        raw,
                        url,
                        "official (NJ Division of Elections SVRS Registration Report)",
                    )
                    saved = True
                    break
            except HTTPError:
                continue
        if not saved:
            yr_links = [
                u for u in all_links if str(year) in u and "registration" in u.lower()
            ]
            logger.warning("missing %d reg PDF; candidates: %s", year, yr_links[:6])


def fetch_turnout_pdfs() -> None:
    """Download official general election voter turnout PDFs for 2020, 2021, 2024, 2025, and 2026."""
    for year in (2020, 2021, 2024, 2025, 2026):
        target = TURNOUT_DIR / f"{year}-official-general-voter-turnout.pdf"
        if target.exists():
            logger.info("exists, skipping: %s", target)
            continue

        page_url = f"{NJ_ELECTIONS_BASE}election-information-{year}.shtml"
        try:
            html = _get(page_url).decode("utf-8", errors="replace")
        except HTTPError as exc:
            logger.warning("could not fetch %s: %s", page_url, exc)
            continue

        hrefs = re.findall(r'href=["\']([^"\']+\.pdf)["\']', html, flags=re.IGNORECASE)
        candidates = [
            urljoin(page_url, h)
            for h in hrefs
            if "general" in h.lower()
            and ("turnout" in h.lower() or "ballots-cast" in h.lower())
            and "special" not in h.lower()
        ]
        candidates.sort(key=lambda u: ("turnout" not in u.lower(), len(u)))
        for url in candidates:
            try:
                raw = _get(url)
                if raw[:4] == b"%PDF":
                    _write_raw(
                        target,
                        raw,
                        url,
                        "certified (NJ Division of Elections Official Turnout Report)",
                    )
                    break
            except HTTPError:
                continue


def fetch_clarity_vote_methods() -> None:
    """Download Clarity ENR sum.json and vote-type details (votes.json / details.json) for all 14 counties."""
    for county, (slug, eid) in sorted(CLARITY_2026.items()):
        stem_prefix = county.lower().replace(" ", "")
        existing = sorted(CLARITY_DIR.glob(f"{stem_prefix}_{eid}_v*_summary.json"))
        if not existing:
            logger.warning("no summary.json cached for %s", county)
            continue
        m = re.search(r"_v(\d+)_summary\.json$", existing[-1].name)
        if not m:
            continue
        ver = m.group(1)
        base = f"{CLARITY_BASE}/{slug}/{eid}/{ver}"

        sum_target = CLARITY_DIR / f"{stem_prefix}_{eid}_v{ver}_sum.json"
        if not sum_target.exists():
            for endpoint in (f"{base}/json/sum.json", f"{base}/json/en/sum.json"):
                try:
                    raw = _get(endpoint)
                    json.loads(raw)
                    _write_raw(
                        sum_target,
                        raw,
                        endpoint,
                        f"unofficial/county-certified ({county.title()} County Clarity ENR summary)",
                    )
                    break
                except (HTTPError, ValueError):
                    continue

        # Also fetch Clarity's official XML or details JSON that carries VoteType breakdowns
        # Clarity ENR serves reports/detailxml.zip OR json/en/votes.json OR json/details.json
        vt_target = CLARITY_DIR / f"{stem_prefix}_{eid}_v{ver}_votetypes.json"
        if not vt_target.exists():
            for endpoint in (
                f"{base}/json/details.json",
                f"{base}/json/en/details.json",
                f"{base}/json/votes.json",
                f"{base}/json/en/votes.json",
                f"{base}/json/vt.json",
            ):
                try:
                    raw = _get(endpoint)
                    json.loads(raw)
                    _write_raw(
                        vt_target,
                        raw,
                        endpoint,
                        f"unofficial/county-certified ({county.title()} County Clarity ENR vote types)",
                    )
                    break
                except (HTTPError, ValueError):
                    continue

        # Fetch Clarity's official detailxml.zip which carries VoteType breakdowns per candidate
        xml_target = CLARITY_DIR / f"{stem_prefix}_{eid}_v{ver}_detailxml.zip"
        if not xml_target.exists():
            endpoint = f"{base}/reports/detailxml.zip"
            try:
                raw = _get(endpoint)
                if raw[:2] == b"PK":
                    _write_raw(
                        xml_target,
                        raw,
                        endpoint,
                        f"unofficial/county-certified ({county.title()} County Clarity ENR detail XML)",
                    )
            except HTTPError as exc:
                logger.info("%s detailxml.zip failed: %s", county, exc)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetch_registration_pdfs()
    fetch_turnout_pdfs()
    fetch_clarity_vote_methods()


if __name__ == "__main__":
    main()
