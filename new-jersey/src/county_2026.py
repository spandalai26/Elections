"""Extract 2026 U.S. Senate county totals from county clerk / board of elections sources.

Sources (see the ``.source.txt`` next to each raw file):
- Clarity ENR summary JSON for counties that publish through Clarity.
- County official summary PDFs (Camden, Hunterdon, Salem, Sussex).
- County official district reports (Bergen: countywide "Contest Total" line;
  Union: sum of per-district TOTAL column; Warren: custom table "Totals" row).

Total votes = Booker + Murphy + other ballot candidates + write-ins where
reported (Atlantic and Essex Clarity summaries omit write-ins, as do the
state's historical NJ DOS PDFs). Over/undervotes are excluded.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber

from src.clarity import CLARITY_2026

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW_2026 = ROOT / "data" / "raw" / "2026"
CLARITY_DIR = RAW_2026 / "clarity"
PDF_DIR = RAW_2026 / "county_pdf"

SENATE_CONTEST = re.compile(r"(UNITED STATES|U\.?\s?S\.?)\s*SENAT", re.IGNORECASE)
NUM = r"\d+(?:,\d{3})*"
BALLOT_CANDIDATE = re.compile(
    r"\b(?:CORY(?:\s+[A-Z]\.?)?\s+BOOKER|JUSTIN(?:\s+[A-Z]\.?)?\s+MURPHY|"
    r"VERONICA(?:\s+[A-Z]\.?)?\s+FERNANDEZ|JOANNE(?:\s+[A-Z]\.?)?\s+KUNIANSKY)\b",
    re.IGNORECASE,
)
AGGREGATE_WRITE_IN = re.compile(
    r"(?i)write[- ]?in(?:[- ]vote| totals)?|personal choice"
)
_CLARITY_VER = re.compile(r"_v(\d+)_summary\.json$")


@dataclass(frozen=True)
class SenateCounty:
    county: str
    dem: int
    rep: int
    total: int
    source: str  # file name the numbers came from


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def _clarity_version(path: Path) -> int:
    m = _CLARITY_VER.search(path.name)
    if not m:
        raise ValueError(f"unexpected Clarity filename: {path.name}")
    return int(m.group(1))


# --------------------------------------------------------------------------- Clarity
def clarity_senate(county: str) -> SenateCounty:
    _site, eid = CLARITY_2026[county]
    files = sorted(
        CLARITY_DIR.glob(f"{county.lower().replace(' ', '')}_{eid}_v*_summary.json"),
        key=_clarity_version,
    )
    if not files:
        raise FileNotFoundError(
            f"no Clarity summary for {county}; run python -m src.clarity"
        )
    path = files[-1]
    contests: list[dict[str, Any]] = json.loads(path.read_text())
    sen = [c for c in contests if SENATE_CONTEST.search(c["C"])]
    if len(sen) != 1:
        raise ValueError(f"{path.name}: expected one Senate contest, found {len(sen)}")
    c = sen[0]
    dem = rep = total = 0
    ballot_rows = write_in_rows = 0
    for name, party, votes in zip(c["CH"], c["P"], c["V"], strict=True):
        # Some counties (Burlington, Cumberland) also list individual write-in names
        # beside the aggregate write-in / "Personal Choice" row; counting both would
        # double-count write-ins, so keep only full ballot-candidate names and the
        # single aggregate write-in row.
        is_ballot = bool(BALLOT_CANDIDATE.search(name))
        is_write_in = bool(AGGREGATE_WRITE_IN.fullmatch(name.strip()))
        if not (is_ballot or is_write_in):
            continue
        if is_ballot:
            ballot_rows += 1
        else:
            write_in_rows += 1
        total += int(votes)
        if party == "DEM":
            dem += int(votes)
        elif party == "REP":
            rep += int(votes)
    if ballot_rows != 4 or write_in_rows > 1:
        raise ValueError(
            f"{path.name}: unexpected Senate rows "
            f"(ballot={ballot_rows}, write_in={write_in_rows})"
        )
    if not (dem and rep):
        raise ValueError(f"{path.name}: DEM/REP rows not found in Senate contest")
    return SenateCounty(county, dem, rep, total, path.name)


# --------------------------------------------------------------------------- summary PDFs
_CANDIDATE_ROW = re.compile(
    r"^(?P<label>.*?(BOOKER|MURPHY|FERNANDEZ|KUNIANSKY|Write-?\s?In(?: Totals)?)\b.*?)\s+(?P<nums>(?:"
    + NUM
    + r")(?:\s+(?:"
    + NUM
    + r"|\d+\.\d+%))*)\s*$",
    re.IGNORECASE,
)


def _row_total(nums: str) -> int:
    """TOTAL column of a result row: the largest count on the line.

    Column order differs by county (Camden/Hunterdon put TOTAL first, Salem last,
    Sussex before a percentage), but TOTAL is always >= each vote-method column.
    """
    return max(_int(t) for t in nums.split() if not t.endswith("%"))


def summary_pdf_senate(county: str, path: Path) -> SenateCounty:
    with pdfplumber.open(path) as pdf:
        lines = [
            ln.strip()
            for page in pdf.pages[:4]
            for ln in (page.extract_text() or "").splitlines()
        ]
    start = next(
        (i for i, ln in enumerate(lines) if SENATE_CONTEST.search(ln)),
        None,
    )
    if start is None:
        raise ValueError(f"{path.name}: Senate contest header not found")
    dem = rep = rows_total = 0
    stated_total: int | None = None
    seen: set[str] = set()
    for ln in lines[start + 1 :]:
        if tv := re.match(r"(?i)^total votes(?: cast)?\s+(.*)$", ln):
            stated_total = _row_total(tv.group(1))
            break
        if re.match(r"(?i)^(contest totals|overvotes|undervotes|not assigned)", ln):
            continue
        if re.search(r"(?i)house of representatives|congress", ln):
            break
        m = _CANDIDATE_ROW.match(ln)
        if not m:
            continue
        label, votes = m.group("label"), _row_total(m.group("nums"))
        key = re.sub(r"[^A-Z]", "", label.upper())
        if key in seen:
            raise ValueError(f"{path.name}: duplicate row {label!r}")
        seen.add(key)
        rows_total += votes
        if "BOOKER" in label.upper():
            dem += votes
        elif "MURPHY" in label.upper():
            rep += votes
    if not (dem and rep):
        raise ValueError(f"{path.name}: Booker/Murphy rows not found")
    total = rows_total
    if stated_total is not None:
        # The stated total can exceed the rows by write-ins listed only by name.
        if not 0 <= stated_total - rows_total < 0.01 * stated_total:
            raise ValueError(
                f"{path.name}: rows {rows_total} vs stated total {stated_total}"
            )
        total = stated_total
    return SenateCounty(county, dem, rep, total, path.name)


# --------------------------------------------------------------------------- Bergen
def bergen_senate(path: Path) -> SenateCounty:
    """Bergen district report: columns Reg, Cast, Turnout%, MURPHY, BOOKER, FERNANDEZ, KUNIANSKY, Write-ins, Total."""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            page_lines = text.splitlines()
            if not page_lines or "UNITED STATES SENATOR" not in page_lines[0]:
                raise ValueError(
                    f"{path.name}: Senate section ended before a Contest Total line"
                )
            m = re.search(r"^Contest Total\s+(.*)$", text, re.MULTILINE)
            if m:
                # "<reg> <cast> <turnout>% <murphy> <booker> <fernandez> <kuniansky> [<write-ins>] <total>"
                if "%" not in m.group(1):
                    raise ValueError(
                        f"{path.name}: unexpected Contest Total row: {m.group(0)}"
                    )
                after_pct = m.group(1).split("%", 1)[1]
                nums = [_int(x) for x in re.findall(NUM, after_pct)]
                if len(nums) not in (5, 6):
                    raise ValueError(
                        f"{path.name}: unexpected Contest Total row: {m.group(0)}"
                    )
                murphy, booker, fern, kun = nums[:4]
                total = nums[-1]
                # The write-in cell is blank on this line; the total still includes write-ins.
                write_ins = total - (murphy + booker + fern + kun)
                if not 0 <= write_ins < 0.01 * total:
                    raise ValueError(
                        f"{path.name}: unexpected Contest Total row: {m.group(0)}"
                    )
                return SenateCounty("BERGEN", booker, murphy, total, path.name)
    raise ValueError(f"{path.name}: no Contest Total line found")


# --------------------------------------------------------------------------- Union
def union_senate(path: Path) -> SenateCounty:
    """Union district report: sum the TOTAL column of each district's Senate block."""
    dem = rep = total = districts = 0
    with pdfplumber.open(path) as pdf:
        # Senate blocks can straddle a page break, so parse the document as one text.
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    for block in text.split("\nUnited States Senator\n")[1:]:
        parts = block.split("\nTotal Votes Cast", 1)
        if len(parts) != 2:
            raise ValueError(
                f"{path.name}: Senate block #{districts + 1} has no total line"
            )
        body, tail = parts
        m = re.match(r"\s+(" + NUM + r")", tail)
        d = re.search(r"^DEM Cory BOOKER\s+(" + NUM + r")", body, re.MULTILINE)
        r = re.search(r"^REP Justin MURPHY\s+(" + NUM + r")", body, re.MULTILINE)
        if not (m and d and r):
            raise ValueError(f"{path.name}: Senate block #{districts + 1} is malformed")
        dem += _int(d.group(1))
        rep += _int(r.group(1))
        total += _int(m.group(1))
        districts += 1
    if districts == 0:
        raise ValueError(f"{path.name}: no district Senate blocks found")
    logger.info("UNION: summed %d district Senate blocks", districts)
    return SenateCounty("UNION", dem, rep, total, path.name)


# --------------------------------------------------------------------------- Warren
def warren_senate(path: Path) -> SenateCounty:
    """Warren "Custom Table Report": per-district rows, then a "Totals" row.

    Columns: Booker, Murphy, Kuniansky, Fernandez, Write-in, Total Votes,
    Overvotes, Undervotes, Contest Total.
    """
    with pdfplumber.open(path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    section = text.split("\nUnited States Senate\n", 1)
    if len(section) != 2:
        raise ValueError(f"{path.name}: no United States Senate section")
    m = re.search(r"^Totals\s+((?:" + NUM + r"\s*){9})$", section[1], re.MULTILINE)
    if not m:
        raise ValueError(f"{path.name}: no Totals row in the Senate section")
    booker, murphy, kun, fern, wi, total, _over, _under, _contest = (
        _int(x) for x in m.group(1).split()
    )
    if booker + murphy + kun + fern + wi != total:
        raise ValueError(
            f"{path.name}: Senate Totals row does not add up: {m.group(0)}"
        )
    return SenateCounty("WARREN", booker, murphy, total, path.name)


# --------------------------------------------------------------------------- all counties
SUMMARY_PDFS = ("CAMDEN", "HUNTERDON", "SALEM", "SUSSEX")
OUT_CSV = ROOT / "data" / "processed" / "sen26_county_official.csv"


def county_senate_2026() -> list[SenateCounty]:
    """Every county with an official county file on disk (missing files are skipped)."""
    out: list[SenateCounty] = []
    for county in CLARITY_2026:
        try:
            out.append(clarity_senate(county))
        except FileNotFoundError:
            logger.warning("%s: no Clarity summary in %s", county, CLARITY_DIR)
    for county in SUMMARY_PDFS:
        path = PDF_DIR / f"{county.lower()}.pdf"
        if path.exists():
            out.append(summary_pdf_senate(county, path))
        else:
            logger.warning("%s: no official county file at %s", county, path)
    for county, fname, parser in (
        ("BERGEN", "bergen.pdf", bergen_senate),
        ("UNION", "union.pdf", union_senate),
        ("WARREN", "warren.pdf", warren_senate),
    ):
        path = PDF_DIR / fname
        if path.exists():
            out.append(parser(path))
        else:
            logger.warning("%s: no official county file at %s", county, path)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = county_senate_2026()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["county", "dem", "rep", "total", "source"])
    for r in sorted(rows, key=lambda r: r.county):
        logger.info(
            "%-10s D %7d  R %7d  T %7d  %+6.2f  (%s)",
            r.county,
            r.dem,
            r.rep,
            r.total,
            (r.dem - r.rep) / r.total * 100,
            r.source,
        )
        writer.writerow([r.county, r.dem, r.rep, r.total, r.source])
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_CSV.write_text(buf.getvalue())
    logger.info("wrote %s (%d counties)", OUT_CSV, len(rows))


if __name__ == "__main__":
    main()
