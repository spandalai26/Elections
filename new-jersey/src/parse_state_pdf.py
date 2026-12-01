"""Parse NJ Division of Elections "Official List" result PDFs into county-level tallies.

The state publishes one PDF per statewide contest (e.g. 2025 governor). Each
candidate block starts with a name/address/party header followed by one line
per county ("ATLANTIC [SLOGAN] 51,201") and a "Total" line. The document ends
with a "Candidate Totals for Party" summary, which is ignored.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

from src.counties import COUNTY_NAMES

logger = logging.getLogger(__name__)

_COUNTY_ALT = "|".join(
    re.escape(c) for c in sorted(COUNTY_NAMES, key=len, reverse=True)
)
COUNTY_LINE = re.compile(rf"^({_COUNTY_ALT})(?:\s+(.*?))?\s+([\d,]+)$")
TOTAL_LINE = re.compile(r"^Total\s+([\d,]+)$")
# Address lines such as "UNION CITY, NJ 07087" must not be read as county tallies.
ADDRESS_TAIL = re.compile(r",\s*[A-Z]{2}\s+\d{5}(-\d{4})?$")
SUMMARY_START = "Candidate Totals for Party"
PAGE_HEADER = re.compile(
    r"^(\d{2}/\d{2}/\d{4} Official List Page|Candidates for |For (SPECIAL )?GENERAL ELECTION|"
    r"Name Address Party County|"
    r"[A-Za-z0-9 ]+ (?:Congressional|Legislative) District:)"
)
PARTY_PATTERNS: dict[str, re.Pattern[str]] = {
    "DEM": re.compile(r"\bDemocratic\b", re.IGNORECASE),
    "REP": re.compile(r"\bRepublican\b", re.IGNORECASE),
}


@dataclass
class CandidateResult:
    name: str
    party: str  # DEM, REP or OTH
    county_votes: dict[str, int]
    reported_total: int


@dataclass
class ContestResult:
    source: Path
    candidates: list[CandidateResult]


def _to_int(s: str) -> int:
    return int(s.replace(",", ""))


def _candidate_name(header_lines: list[str]) -> str:
    first = header_lines[0]
    # Name runs until the write-in/incumbent markers or the start of the address.
    m = re.match(r"^(.*?)(?:\s+\(w\)|\s+\*|\s+P\.?\s?O\.?\s+BOX|\s+\d)", first)
    return (m.group(1) if m else first).strip()


def _classify_party(text: str) -> str:
    for party, pat in PARTY_PATTERNS.items():
        if pat.search(text):
            return party
    return "OTH"


def parse_contest_pdf(path: Path) -> ContestResult:
    with pdfplumber.open(path) as pdf:
        lines = [
            ln.strip()
            for page in pdf.pages
            for ln in (page.extract_text() or "").splitlines()
            if ln.strip()
        ]

    candidates: list[CandidateResult] = []
    header: list[str] = []
    votes: dict[str, int] = {}
    county_text: list[str] = []
    section_start = 0

    for ln in lines:
        if ln.startswith(SUMMARY_START):
            break
        if PAGE_HEADER.match(ln):
            continue
        if m := TOTAL_LINE.match(ln):
            reported = _to_int(m.group(1))
            if not votes:
                if not header and len(candidates) > section_start:
                    section_sum = sum(
                        c.reported_total for c in candidates[section_start:]
                    )
                    if reported != section_sum:
                        raise ValueError(
                            f"{path.name}: contest total {reported} != "
                            f"candidate sum {section_sum}"
                        )
                    section_start = len(candidates)
                    continue
                raise ValueError(
                    f"{path.name}: Total line with no county rows: {header[:1]}"
                )
            party = _classify_party(" ".join(header + county_text))
            candidates.append(
                CandidateResult(_candidate_name(header), party, votes, reported)
            )
            header, votes, county_text = [], {}, []
            continue
        if (m := COUNTY_LINE.match(ln)) and not ADDRESS_TAIL.search(ln):
            county = m.group(1)
            if county in votes:
                raise ValueError(
                    f"{path.name}: duplicate county {county} for {header[:1]}"
                )
            votes[county] = _to_int(m.group(3))
            if m.group(2):
                county_text.append(m.group(2))
            continue
        if votes:
            raise ValueError(
                f"{path.name}: unexpected line inside county block: {ln!r}"
            )
        header.append(ln)

    if votes:
        raise ValueError(f"{path.name}: unclosed county block for {header[:1]}")
    if not candidates:
        raise ValueError(f"{path.name}: no candidates parsed")
    for c in candidates:
        if sum(c.county_votes.values()) != c.reported_total:
            raise ValueError(f"{path.name}: {c.name} county sum != reported total")
    logger.info("%s: %d candidates", path.name, len(candidates))
    return ContestResult(path, candidates)
