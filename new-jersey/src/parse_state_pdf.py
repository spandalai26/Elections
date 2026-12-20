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


_CD_HEADER = re.compile(
    r"^(First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth)"
    r"\s+Congressional\s+District:",
    re.IGNORECASE,
)
_CD_CONT_LINE = re.compile(r"^(?:[A-Z\s()\-]+)?Counties$")
_HOUSE_PAGE_HEADER = re.compile(
    r"^(\d{2}/\d{2}/\d{4} Official List Page|Candidates for |"
    r"For (?:GENERAL ELECTION|1 Election)|Name Address Party County)"
)
_ORDINAL_TO_CD: dict[str, str] = {
    "first": "NJ-01",
    "second": "NJ-02",
    "third": "NJ-03",
    "fourth": "NJ-04",
    "fifth": "NJ-05",
    "sixth": "NJ-06",
    "seventh": "NJ-07",
    "eighth": "NJ-08",
    "ninth": "NJ-09",
    "tenth": "NJ-10",
    "eleventh": "NJ-11",
    "twelfth": "NJ-12",
}


@dataclass(frozen=True)
class DistrictResult:
    cd: str
    dem_name: str
    rep_name: str
    dem: int
    rep: int
    total: int
    margin: float
    county_votes: dict[str, tuple[int, int, int]]


def parse_house_pdf(path: Path) -> dict[str, DistrictResult]:
    """Parse an NJ Division of Elections certified U.S. House PDF (all 12 districts)."""
    with pdfplumber.open(path) as pdf:
        lines = [
            ln.strip()
            for page in pdf.pages
            for ln in (page.extract_text() or "").splitlines()
            if ln.strip()
        ]

    current_cd: str | None = None
    by_cd: dict[str, list[dict[str, object]]] = {}
    header: list[str] = []
    votes: dict[str, int] = {}
    county_text: list[str] = []
    skip_cd_continuation = False

    for ln in lines:
        if ln.startswith(SUMMARY_START):
            break
        if m := _CD_HEADER.match(ln):
            new_cd = _ORDINAL_TO_CD[m.group(1).lower()]
            skip_cd_continuation = not ln.endswith("Counties")
            if new_cd != current_cd:
                current_cd = new_cd
                by_cd.setdefault(current_cd, [])
                header, votes, county_text = [], {}, []
            continue
        if skip_cd_continuation:
            if _CD_CONT_LINE.match(ln) or "Counties" in ln:
                skip_cd_continuation = False
                continue
            skip_cd_continuation = False
        if _HOUSE_PAGE_HEADER.match(ln):
            continue
        if m := TOTAL_LINE.match(ln):
            reported = _to_int(m.group(1))
            if current_cd is None:
                raise ValueError(f"{path.name}: Total line before any CD header")
            if not votes:
                sec_sum = sum(int(str(c["total"])) for c in by_cd[current_cd])
                if reported != sec_sum:
                    raise ValueError(
                        f"{path.name} {current_cd}: section total {reported} != {sec_sum}"
                    )
                header, votes, county_text = [], {}, []
                continue
            if sum(votes.values()) != reported:
                raise ValueError(
                    f"{path.name} {current_cd} {header[:1]}: "
                    f"county sum {sum(votes.values())} != {reported}"
                )
            party = _classify_party(" ".join(header + county_text))
            name = _candidate_name(header) if header else ""
            by_cd[current_cd].append(
                {
                    "name": name,
                    "party": party,
                    "votes": dict(votes),
                    "total": reported,
                }
            )
            header, votes, county_text = [], {}, []
            continue
        if (m := COUNTY_LINE.match(ln)) and not ADDRESS_TAIL.search(ln):
            votes[m.group(1)] = _to_int(m.group(3))
            if m.group(2):
                county_text.append(m.group(2))
            continue
        header.append(ln)

    if len(by_cd) != 12:
        raise ValueError(f"{path.name}: expected 12 CDs, got {len(by_cd)}")

    out: dict[str, DistrictResult] = {}
    for cd, cands in sorted(by_cd.items()):
        dems = [c for c in cands if c["party"] == "DEM"]
        reps = [c for c in cands if c["party"] == "REP"]
        dem = sum(int(str(c["total"])) for c in dems)
        rep = sum(int(str(c["total"])) for c in reps)
        tot = sum(int(str(c["total"])) for c in cands)
        counties_set: set[str] = set()
        for c in cands:
            c_votes = c["votes"]
            assert isinstance(c_votes, dict)
            counties_set.update(str(k) for k in c_votes)
        county_votes: dict[str, tuple[int, int, int]] = {}
        for cnty in sorted(counties_set):
            c_d = sum(
                int(c["votes"].get(cnty, 0))
                for c in dems
                if isinstance(c["votes"], dict)
            )
            c_r = sum(
                int(c["votes"].get(cnty, 0))
                for c in reps
                if isinstance(c["votes"], dict)
            )
            c_t = sum(
                int(c["votes"].get(cnty, 0))
                for c in cands
                if isinstance(c["votes"], dict)
            )
            county_votes[cnty] = (c_d, c_r, c_t)
        margin = (dem - rep) / tot * 100.0 if tot > 0 else 0.0
        out[cd] = DistrictResult(
            cd=cd,
            dem_name=str(dems[0]["name"]) if dems else "",
            rep_name=str(reps[0]["name"]) if reps else "",
            dem=dem,
            rep=rep,
            total=tot,
            margin=margin,
            county_votes=county_votes,
        )
    logger.info("%s: %d districts", path.name, len(out))
    return out
