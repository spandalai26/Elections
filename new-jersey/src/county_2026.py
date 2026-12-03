"""Extract 2026 U.S. Senate and U.S. House totals from official county sources.

Sources (see the ``.source.txt`` next to each raw file):
- Clarity ENR summary JSON for counties that publish through Clarity.
- County official summary PDFs (Camden, Hunterdon, Salem, Sussex).
- County official district reports (Bergen: countywide "Contest Total" lines;
  Union: sum of per-district TOTAL column; Warren: custom table "Totals" rows).

Total votes = DEM + REP + other ballot candidates + write-ins where reported
(Atlantic and Essex Clarity summaries omit write-ins, as do the state's
historical NJ DOS PDFs). Over/undervotes are excluded.

Outputs:
- ``data/processed/sen26_county_official.csv`` (21 county rows)
- ``data/processed/house26_county_district.csv`` (41 county x district rows)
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
from src.counties import COUNTY_FIPS

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW_2026 = ROOT / "data" / "raw" / "2026"
CLARITY_DIR = RAW_2026 / "clarity"
PDF_DIR = RAW_2026 / "county_pdf"

SENATE_CONTEST = re.compile(r"(UNITED STATES|U\.?\s?S\.?)\s*SENAT", re.IGNORECASE)
HOUSE_CONTEST = re.compile(
    r"(?:house\s+of\s+rep(?:resentative)?s?|member\s+of\s+congress|u\.?\s?s\.?\s*representative)",
    re.IGNORECASE,
)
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
_CD_PREFIX = re.compile(r"\bCD\s*(?P<num>1[0-2]|[1-9])\b", re.IGNORECASE)
_CD_ORDINAL = re.compile(r"\b(?P<num>1[0-2]|[1-9])(?:st|nd|rd|th)\b", re.IGNORECASE)


@dataclass(frozen=True)
class DistrictSpec:
    cd: str
    counties: tuple[str, ...]
    contested: bool
    dem_pattern: str
    rep_pattern: str | None
    other_patterns: tuple[str, ...]

    @property
    def all_patterns(self) -> tuple[str, ...]:
        pats = [self.dem_pattern]
        if self.rep_pattern is not None:
            pats.append(self.rep_pattern)
        pats.extend(self.other_patterns)
        return tuple(pats)


# Official 2026 U.S. House ballot candidates from NJ Division of Elections
# (data/raw/2026/2026-official-general-candidates-us-house-0904.pdf).
HOUSE_DISTRICTS_2026: dict[str, DistrictSpec] = {
    "NJ-01": DistrictSpec(
        "NJ-01",
        ("BURLINGTON", "CAMDEN", "GLOUCESTER"),
        True,
        r"\bDONALD\s+NORCROSS\b",
        r"\bDAMON\s+GALDO\b",
        (),
    ),
    "NJ-02": DistrictSpec(
        "NJ-02",
        ("ATLANTIC", "CAPE MAY", "CUMBERLAND", "GLOUCESTER", "OCEAN", "SALEM"),
        True,
        r"\bZACK\s+MULLOCK\b",
        r"\bJEFF\s+VAN\s+DREW\b",
        (r"\bRAMON\s+MORA\b",),
    ),
    "NJ-03": DistrictSpec(
        "NJ-03",
        ("BURLINGTON", "MERCER", "MONMOUTH"),
        True,
        r"\bHERB(?:ERT)?\s+CONAWAY\b",
        r"\bMICHAEL\s+P\.?\s+MCGUIRE\b",
        (r"\bRYAN\s+MICHAEL\s+KELLY\b", r"\bSTEVEN\s+WELZER\b"),
    ),
    "NJ-04": DistrictSpec(
        "NJ-04",
        ("MONMOUTH", "OCEAN"),
        True,
        r"\bRACHEL\s+PEACE\b",
        r"\bCHRISTOPHER\s+H\.?\s+SMITH\b",
        (),
    ),
    "NJ-05": DistrictSpec(
        "NJ-05",
        ("BERGEN", "PASSAIC", "SUSSEX"),
        True,
        r"\bJOSH\s+GOTTHEIMER\b",
        r"\bSEAN\s+KIRRANE\b",
        (r"\bADAM\s+RUEDA\b",),
    ),
    "NJ-06": DistrictSpec(
        "NJ-06",
        ("MIDDLESEX", "MONMOUTH"),
        True,
        r"\bFRANK\s+PALLONE\b",
        r"\bHILLARY\s+HERZIG\b",
        (),
    ),
    "NJ-07": DistrictSpec(
        "NJ-07",
        ("HUNTERDON", "MORRIS", "SOMERSET", "SUSSEX", "UNION", "WARREN"),
        True,
        r"\bREBECCA\s+BENNETT\b",
        r"\bTHOMAS\s+H\.?\s+KEAN\b",
        (r"\bSEAMUS\s+PATRICK\s+O['’]TOOLE\b",),
    ),
    "NJ-08": DistrictSpec(
        "NJ-08",
        ("ESSEX", "HUDSON", "UNION"),
        False,
        r"\bROB\s+MENENDEZ\b",
        None,
        (
            r"\bARISTOTLE\s+ELIOPOULOS\b",
            r"\bCRAIG\s+HONTS\b",
            r"\bDA['’]SHONE\s+HUGHEY\b",
        ),
    ),
    "NJ-09": DistrictSpec(
        "NJ-09",
        ("BERGEN", "HUDSON", "PASSAIC"),
        True,
        r"\bNELIDA\s+POU\b",
        r"\bROSIE\s+PINO\b",
        (r"\bTERRISA\s+BUKOVINAC\b",),
    ),
    "NJ-10": DistrictSpec(
        "NJ-10",
        ("ESSEX", "HUDSON", "UNION"),
        True,
        r"\bLAMONICA\s+R\.?\s+MCIVER\b",
        r"\bCARMEN\s+BUCCO\b",
        (),
    ),
    "NJ-11": DistrictSpec(
        "NJ-11",
        ("ESSEX", "MORRIS", "PASSAIC"),
        True,
        r"\bANALILIA\s+MEJIA\b",
        r"\bJOE\s+HATHAWAY\b",
        (r"\bALAN\s+B\.?\s+BOND\b",),
    ),
    "NJ-12": DistrictSpec(
        "NJ-12",
        ("MERCER", "MIDDLESEX", "SOMERSET", "UNION"),
        True,
        r"\bADAM\s+HAMAWY\b",
        r"\bGREGG\s+MELE\b",
        (r"\bANDRES\s+JINETE\b", r"\bWINSTON\s+JORDAN\b"),
    ),
}

COUNTY_CDS_2026: dict[str, tuple[str, ...]] = {
    county: tuple(
        cd
        for cd, spec in sorted(HOUSE_DISTRICTS_2026.items())
        if county in spec.counties
    )
    for county in COUNTY_FIPS
}


@dataclass(frozen=True)
class SenateCounty:
    county: str
    dem: int
    rep: int
    total: int
    source: str  # file name the numbers came from


@dataclass(frozen=True)
class HouseCountyDistrict:
    county: str
    cd: str
    contested: bool
    dem: int
    rep: int
    total: int
    source: str


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def _clarity_version(path: Path) -> int:
    m = _CLARITY_VER.search(path.name)
    if not m:
        raise ValueError(f"unexpected Clarity filename: {path.name}")
    return int(m.group(1))


def _latest_clarity_summary(county: str) -> Path:
    _site, eid = CLARITY_2026[county]
    files = sorted(
        CLARITY_DIR.glob(f"{county.lower().replace(' ', '')}_{eid}_v*_summary.json"),
        key=_clarity_version,
    )
    if not files:
        raise FileNotFoundError(
            f"no Clarity summary for {county}; run python -m src.clarity"
        )
    return files[-1]


def _extract_cd(title: str, county: str) -> str:
    """Resolve a House contest header to 'NJ-01'..'NJ-12', validating against the county."""
    m = _CD_PREFIX.search(title) or _CD_ORDINAL.search(title)
    expected = COUNTY_CDS_2026[county]
    if m:
        cd = f"NJ-{int(m.group('num')):02d}"
        if cd not in expected:
            raise ValueError(
                f"{county}: parsed {cd} from {title!r}, expected one of {expected}"
            )
        return cd
    if len(expected) == 1:
        return expected[0]
    raise ValueError(f"{county}: cannot determine CD from title {title!r}")


# --------------------------------------------------------------------------- Clarity
def clarity_senate(county: str) -> SenateCounty:
    path = _latest_clarity_summary(county)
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


def clarity_house(county: str) -> list[HouseCountyDistrict]:
    path = _latest_clarity_summary(county)
    contests: list[dict[str, Any]] = json.loads(path.read_text())
    house_contests = [c for c in contests if HOUSE_CONTEST.search(c["C"])]
    expected_cds = set(COUNTY_CDS_2026[county])
    out: list[HouseCountyDistrict] = []
    seen_cds: set[str] = set()
    for c in house_contests:
        cd = _extract_cd(c["C"], county)
        if cd in seen_cds:
            raise ValueError(f"{path.name}: duplicate House contest for {cd}")
        seen_cds.add(cd)
        spec = HOUSE_DISTRICTS_2026[cd]
        dem_re = re.compile(spec.dem_pattern, re.IGNORECASE)
        rep_re = (
            re.compile(spec.rep_pattern, re.IGNORECASE)
            if spec.rep_pattern is not None
            else None
        )
        other_res = [re.compile(p, re.IGNORECASE) for p in spec.other_patterns]

        dem = rep = total = 0
        ballot_rows = write_in_rows = 0
        for name, _party, votes in zip(c["CH"], c["P"], c["V"], strict=True):
            v = int(votes)
            if dem_re.search(name):
                dem += v
                total += v
                ballot_rows += 1
            elif rep_re is not None and rep_re.search(name):
                rep += v
                total += v
                ballot_rows += 1
            elif any(rx.search(name) for rx in other_res):
                total += v
                ballot_rows += 1
            elif AGGREGATE_WRITE_IN.fullmatch(name.strip()):
                total += v
                write_in_rows += 1
        if ballot_rows != len(spec.all_patterns) or write_in_rows > 1:
            raise ValueError(
                f"{path.name} ({cd}): unexpected House rows "
                f"(ballot={ballot_rows}/{len(spec.all_patterns)}, "
                f"write_in={write_in_rows})"
            )
        if (
            dem <= 0
            or (spec.contested and rep <= 0)
            or (not spec.contested and rep != 0)
        ):
            raise ValueError(
                f"{path.name} ({cd}): invalid DEM/REP counts (dem={dem}, rep={rep})"
            )
        out.append(
            HouseCountyDistrict(
                county=county,
                cd=cd,
                contested=spec.contested,
                dem=dem,
                rep=rep,
                total=total,
                source=path.name,
            )
        )
    if seen_cds != expected_cds:
        raise ValueError(
            f"{path.name}: found House CDs {sorted(seen_cds)}, "
            f"expected {sorted(expected_cds)}"
        )
    return sorted(out, key=lambda r: r.cd)


# --------------------------------------------------------------------------- summary PDFs
_CANDIDATE_ROW = re.compile(
    r"^(?P<label>.*?(BOOKER|MURPHY|FERNANDEZ|KUNIANSKY|Write-?\s?In(?: Totals)?)\b.*?)\s+(?P<nums>(?:"
    + NUM
    + r")(?:\s+(?:"
    + NUM
    + r"|\d+\.\d+%))*)\s*$",
    re.IGNORECASE,
)
_SUMMARY_ROW_NUMS = re.compile(
    r"^(?P<label>.+?)\s+(?P<nums>(?:"
    + NUM
    + r")(?:\s+(?:"
    + NUM
    + r"|\d+\.\d+%))*)\s*$"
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


def summary_pdf_house(county: str, path: Path) -> list[HouseCountyDistrict]:
    with pdfplumber.open(path) as pdf:
        lines = [
            ln.strip()
            for page in pdf.pages[:4]
            for ln in (page.extract_text() or "").splitlines()
        ]
    header_indices = [i for i, ln in enumerate(lines) if HOUSE_CONTEST.search(ln)]
    expected_cds = set(COUNTY_CDS_2026[county])
    if not header_indices:
        raise ValueError(f"{path.name}: House contest header not found")

    out: list[HouseCountyDistrict] = []
    seen_cds: set[str] = set()
    for pos, start in enumerate(header_indices):
        cd = _extract_cd(lines[start], county)
        if cd in seen_cds:
            raise ValueError(f"{path.name}: duplicate House contest for {cd}")
        seen_cds.add(cd)
        spec = HOUSE_DISTRICTS_2026[cd]
        dem_re = re.compile(spec.dem_pattern, re.IGNORECASE)
        rep_re = (
            re.compile(spec.rep_pattern, re.IGNORECASE)
            if spec.rep_pattern is not None
            else None
        )
        other_res = [re.compile(p, re.IGNORECASE) for p in spec.other_patterns]
        end = header_indices[pos + 1] if pos + 1 < len(header_indices) else len(lines)

        dem = rep = rows_total = 0
        ballot_rows = write_in_rows = 0
        stated_total: int | None = None
        for ln in lines[start + 1 : end]:
            if tv := re.match(r"(?i)^total votes(?: cast)?\s+(.*)$", ln):
                stated_total = _row_total(tv.group(1))
                break
            if re.match(
                r"(?i)^(county clerk|board of county|county commissioner|sheriff|surrogate)\b",
                ln,
            ):
                break
            if re.match(r"(?i)^(contest totals|overvotes|undervotes|not assigned)", ln):
                continue
            m = _SUMMARY_ROW_NUMS.match(ln)
            if not m:
                continue
            label = m.group("label").strip()
            votes = _row_total(m.group("nums"))
            if dem_re.search(label):
                dem += votes
                rows_total += votes
                ballot_rows += 1
            elif rep_re is not None and rep_re.search(label):
                rep += votes
                rows_total += votes
                ballot_rows += 1
            elif any(rx.search(label) for rx in other_res):
                rows_total += votes
                ballot_rows += 1
            elif AGGREGATE_WRITE_IN.fullmatch(label):
                rows_total += votes
                write_in_rows += 1
        if ballot_rows != len(spec.all_patterns) or write_in_rows > 1:
            raise ValueError(
                f"{path.name} ({cd}): unexpected House rows "
                f"(ballot={ballot_rows}/{len(spec.all_patterns)}, "
                f"write_in={write_in_rows})"
            )
        if dem <= 0 or (spec.contested and rep <= 0):
            raise ValueError(f"{path.name} ({cd}): DEM/REP rows not found")
        total = rows_total
        if stated_total is not None:
            if not 0 <= stated_total - rows_total < 0.01 * stated_total:
                raise ValueError(
                    f"{path.name} ({cd}): rows {rows_total} vs stated total {stated_total}"
                )
            total = stated_total
        out.append(
            HouseCountyDistrict(
                county=county,
                cd=cd,
                contested=spec.contested,
                dem=dem,
                rep=rep,
                total=total,
                source=path.name,
            )
        )
    if seen_cds != expected_cds:
        raise ValueError(
            f"{path.name}: found House CDs {sorted(seen_cds)}, "
            f"expected {sorted(expected_cds)}"
        )
    return sorted(out, key=lambda r: r.cd)


# --------------------------------------------------------------------------- Bergen
def _bergen_contest_total_nums(text: str, path: Path) -> list[int] | None:
    m = re.search(r"^Contest Total\s+(.*)$", text, re.MULTILINE)
    if not m:
        return None
    if "%" not in m.group(1):
        raise ValueError(f"{path.name}: unexpected Contest Total row: {m.group(0)}")
    after_pct = m.group(1).split("%", 1)[1]
    return [_int(x) for x in re.findall(NUM, after_pct)]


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
            nums = _bergen_contest_total_nums(text, path)
            if nums is not None:
                if len(nums) not in (5, 6):
                    raise ValueError(
                        f"{path.name}: unexpected Senate Contest Total numbers: {nums}"
                    )
                murphy, booker, fern, kun = nums[:4]
                total = nums[-1]
                # The write-in cell is blank on this line; the total still includes write-ins.
                write_ins = total - (murphy + booker + fern + kun)
                if not 0 <= write_ins < 0.01 * total:
                    raise ValueError(
                        f"{path.name}: Senate Contest Total does not reconcile: {nums}"
                    )
                return SenateCounty("BERGEN", booker, murphy, total, path.name)
    raise ValueError(f"{path.name}: no Contest Total line found")


def bergen_house(path: Path) -> list[HouseCountyDistrict]:
    """Bergen district report: 5th CD (Kirrane, Gottheimer, Rueda) and 9th CD (Pino, Pou, Bukovinac)."""
    found: dict[str, HouseCountyDistrict] = {}
    in_house = False
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            page_lines = text.splitlines()
            if not page_lines:
                continue
            first = page_lines[0]
            if "MEMBER OF THE HOUSE OF REPRESENTATIVES" in first:
                in_house = True
            elif in_house:
                break
            else:
                continue
            nums = _bergen_contest_total_nums(text, path)
            if nums is None:
                continue
            second = page_lines[1] if len(page_lines) > 1 else ""
            cd = _extract_cd(second, "BERGEN")
            if len(nums) not in (4, 5):
                raise ValueError(
                    f"{path.name} ({cd}): unexpected House Contest Total numbers: {nums}"
                )
            # Both Bergen House contests list REP first, DEM second, 3rd-party third, Total last.
            rep, dem, other = nums[:3]
            total = nums[-1]
            write_ins = total - (rep + dem + other)
            if not 0 <= write_ins < 0.01 * total:
                raise ValueError(
                    f"{path.name} ({cd}): House Contest Total does not reconcile: {nums}"
                )
            found[cd] = HouseCountyDistrict(
                county="BERGEN",
                cd=cd,
                contested=True,
                dem=dem,
                rep=rep,
                total=total,
                source=path.name,
            )
            if set(found) == set(COUNTY_CDS_2026["BERGEN"]):
                break
    if set(found) != set(COUNTY_CDS_2026["BERGEN"]):
        raise ValueError(
            f"{path.name}: found Bergen House CDs {sorted(found)}, "
            f"expected {sorted(COUNTY_CDS_2026['BERGEN'])}"
        )
    return [found[cd] for cd in sorted(found)]


# --------------------------------------------------------------------------- Union
def union_federal(path: Path) -> tuple[SenateCounty, list[HouseCountyDistrict]]:
    """Union district report: single pass summing per-district Senate and House TOTAL columns."""
    sen_dem = sen_rep = sen_total = districts = 0
    house_totals: dict[str, list[int]] = {}
    with pdfplumber.open(path) as pdf:
        # Contest blocks can straddle a page break, so parse the document as one text.
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    for block in text.split("\nUnited States Senator\n")[1:]:
        parts = block.split("\nTotal Votes Cast", 1)
        if len(parts) != 2:
            raise ValueError(
                f"{path.name}: Senate block #{districts + 1} has no total line"
            )
        body, rest = parts
        m = re.match(r"\s+(" + NUM + r")", rest)
        d = re.search(r"^DEM Cory BOOKER\s+(" + NUM + r")", body, re.MULTILINE)
        r = re.search(r"^REP Justin MURPHY\s+(" + NUM + r")", body, re.MULTILINE)
        if not (m and d and r):
            raise ValueError(f"{path.name}: Senate block #{districts + 1} is malformed")
        sen_dem += _int(d.group(1))
        sen_rep += _int(r.group(1))
        sen_total += _int(m.group(1))
        districts += 1

        hm = re.search(
            r"\n(Member of House of Representatives [^\n]+)\n",
            rest,
        )
        if not hm:
            raise ValueError(
                f"{path.name}: House block missing after Senate block #{districts}"
            )
        cd = _extract_cd(hm.group(1), "UNION")
        spec = HOUSE_DISTRICTS_2026[cd]
        h_parts = rest[hm.end() :].split("\nTotal Votes Cast", 1)
        if len(h_parts) != 2:
            raise ValueError(
                f"{path.name}: House block #{districts} ({cd}) has no total line"
            )
        h_body, h_tail = h_parts
        ht = re.match(r"\s+(" + NUM + r")", h_tail)
        hd = re.search(
            r"^DEM [^\n]*?" + spec.dem_pattern + r"[^\n]*?\s+(" + NUM + r")",
            h_body,
            re.MULTILINE | re.IGNORECASE,
        )
        if not (ht and hd):
            raise ValueError(
                f"{path.name}: House block #{districts} ({cd}) is malformed"
            )
        h_rep_val = 0
        if spec.rep_pattern is not None:
            hr = re.search(
                r"^REP [^\n]*?" + spec.rep_pattern + r"[^\n]*?\s+(" + NUM + r")",
                h_body,
                re.MULTILINE | re.IGNORECASE,
            )
            if not hr:
                raise ValueError(
                    f"{path.name}: House block #{districts} ({cd}) missing REP row"
                )
            h_rep_val = _int(hr.group(1))
        acc = house_totals.setdefault(cd, [0, 0, 0])
        acc[0] += _int(hd.group(1))
        acc[1] += h_rep_val
        acc[2] += _int(ht.group(1))

    if districts == 0:
        raise ValueError(f"{path.name}: no district Senate blocks found")
    expected_cds = set(COUNTY_CDS_2026["UNION"])
    if set(house_totals) != expected_cds:
        raise ValueError(
            f"{path.name}: found Union House CDs {sorted(house_totals)}, "
            f"expected {sorted(expected_cds)}"
        )
    logger.info("UNION: summed %d district Senate & House blocks", districts)
    senate = SenateCounty("UNION", sen_dem, sen_rep, sen_total, path.name)
    house = [
        HouseCountyDistrict(
            county="UNION",
            cd=cd,
            contested=HOUSE_DISTRICTS_2026[cd].contested,
            dem=house_totals[cd][0],
            rep=house_totals[cd][1],
            total=house_totals[cd][2],
            source=path.name,
        )
        for cd in sorted(house_totals)
    ]
    return senate, house


def union_senate(path: Path) -> SenateCounty:
    """Union district report: sum the TOTAL column of each district's Senate block."""
    senate, _ = union_federal(path)
    return senate


def union_house(path: Path) -> list[HouseCountyDistrict]:
    """Union district report: sum the TOTAL column of each district's House block by CD."""
    _, house = union_federal(path)
    return house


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


def warren_house(path: Path) -> list[HouseCountyDistrict]:
    """Warren "Custom Table Report": 7th CD Totals row.

    Columns: Bennett, Kean, O'Toole, Write-in, Total Votes, Overvotes,
    Undervotes, Contest Total.
    """
    with pdfplumber.open(path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    section = text.split(
        "\nMember of the House of Representatives - 7th Congressional District\n", 1
    )
    if len(section) != 2:
        raise ValueError(f"{path.name}: no 7th Congressional District section")
    m = re.search(r"^Totals\s+((?:" + NUM + r"\s*){8})$", section[1], re.MULTILINE)
    if not m:
        raise ValueError(f"{path.name}: no Totals row in the House section")
    bennett, kean, otoole, wi, total, _over, _under, _contest = (
        _int(x) for x in m.group(1).split()
    )
    if bennett + kean + otoole + wi != total:
        raise ValueError(f"{path.name}: House Totals row does not add up: {m.group(0)}")
    return [
        HouseCountyDistrict(
            county="WARREN",
            cd="NJ-07",
            contested=True,
            dem=bennett,
            rep=kean,
            total=total,
            source=path.name,
        )
    ]


# --------------------------------------------------------------------------- all counties
SUMMARY_PDFS = ("CAMDEN", "HUNTERDON", "SALEM", "SUSSEX")
OUT_CSV = ROOT / "data" / "processed" / "sen26_county_official.csv"
HOUSE_OUT_CSV = ROOT / "data" / "processed" / "house26_county_district.csv"


def county_federal_2026() -> tuple[list[SenateCounty], list[HouseCountyDistrict]]:
    """Extract 2026 Senate and House official county results in one pass."""
    senate_out: list[SenateCounty] = []
    house_out: list[HouseCountyDistrict] = []
    for county in CLARITY_2026:
        try:
            senate_out.append(clarity_senate(county))
            house_out.extend(clarity_house(county))
        except FileNotFoundError:
            logger.warning("%s: no Clarity summary in %s", county, CLARITY_DIR)
    for county in SUMMARY_PDFS:
        path = PDF_DIR / f"{county.lower()}.pdf"
        if path.exists():
            senate_out.append(summary_pdf_senate(county, path))
            house_out.extend(summary_pdf_house(county, path))
        else:
            logger.warning("%s: no official county file at %s", county, path)
    bergen_path = PDF_DIR / "bergen.pdf"
    if bergen_path.exists():
        senate_out.append(bergen_senate(bergen_path))
        house_out.extend(bergen_house(bergen_path))
    else:
        logger.warning("BERGEN: no official county file at %s", bergen_path)
    union_path = PDF_DIR / "union.pdf"
    if union_path.exists():
        u_sen, u_house = union_federal(union_path)
        senate_out.append(u_sen)
        house_out.extend(u_house)
    else:
        logger.warning("UNION: no official county file at %s", union_path)
    warren_path = PDF_DIR / "warren.pdf"
    if warren_path.exists():
        senate_out.append(warren_senate(warren_path))
        house_out.extend(warren_house(warren_path))
    else:
        logger.warning("WARREN: no official county file at %s", warren_path)
    return senate_out, house_out


def county_senate_2026() -> list[SenateCounty]:
    """Every county with an official county file on disk (missing files are skipped)."""
    senate_out, _ = county_federal_2026()
    return senate_out


def _write_senate_csv(rows: list[SenateCounty], path: Path = OUT_CSV) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["county", "dem", "rep", "total", "source"])
    for r in sorted(rows, key=lambda r: r.county):
        logger.info(
            "SEN %-10s D %7d  R %7d  T %7d  %+6.2f  (%s)",
            r.county,
            r.dem,
            r.rep,
            r.total,
            (r.dem - r.rep) / r.total * 100,
            r.source,
        )
        writer.writerow([r.county, r.dem, r.rep, r.total, r.source])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buf.getvalue())
    logger.info("wrote %s (%d counties)", path, len(rows))


def _write_house_csv(
    rows: list[HouseCountyDistrict], path: Path = HOUSE_OUT_CSV
) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["county", "fips", "cd", "contested", "dem", "rep", "total", "margin", "source"]
    )
    for r in sorted(rows, key=lambda r: (COUNTY_FIPS[r.county], r.cd)):
        margin_str = f"{(r.dem - r.rep) / r.total * 100:.2f}" if r.contested else ""
        logger.info(
            "HSE %-10s %s %s D %7d  R %7d  T %7d  %7s  (%s)",
            r.county,
            r.cd,
            "C" if r.contested else "U",
            r.dem,
            r.rep,
            r.total,
            margin_str or "uncont.",
            r.source,
        )
        writer.writerow(
            [
                r.county,
                COUNTY_FIPS[r.county],
                r.cd,
                r.contested,
                r.dem,
                r.rep,
                r.total,
                margin_str,
                r.source,
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buf.getvalue())
    logger.info("wrote %s (%d county-district rows)", path, len(rows))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    senate_rows, house_rows = county_federal_2026()
    _write_senate_csv(senate_rows)
    _write_house_csv(house_rows)


if __name__ == "__main__":
    main()
