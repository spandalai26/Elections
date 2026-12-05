"""Build Story 03 ("The House Map & Bergen's Mirror-Image Split") datasets and GeoJSON.

Combines:
- 2022 & 2024 NJ Division of Elections certified U.S. House PDFs (same post-2021
  redistricting map as 2026) across all 12 districts and 41 county-district pairs.
- 2026 official U.S. House & Senate county/district tables from ``src.build_senate_vs_house``
  plus the April 16, 2026 NJ-11 certified special general election PDF.
- 2026 Bergen County official district report (``data/raw/2026/county_pdf/bergen.pdf``)
  for all 70 municipalities across U.S. Senate, NJ-05, NJ-09, and County Executive,
  plus all 23 Teaneck voting districts—reconciled 100% against Bergen Contest Totals.
- 2024 President, 2024 U.S. Senate, and 2025 Governor certified Bergen County
  municipal PDFs from NJ Division of Elections.
- Official 119th Congress NJ Congressional District boundaries (Census TIGERweb)
  and 70 Bergen County municipality boundaries (NJGIN).

Outputs:
- ``data/processed/house_districts_2022_2026.csv``
- ``data/processed/house_county_district_2022_2026.csv``
- ``data/processed/bergen_municipal_2024_2026.csv``
- ``data/processed/teaneck_precincts_2026.csv``
- ``outputs/nj_cds_2026.geojson`` & ``docs/data/nj_cds.geojson``
- ``outputs/bergen_municipal_2026.geojson`` & ``docs/data/bergen_munis.geojson``
- ``docs/data/house_story_data.json``

Run: uv run python -m src.house_story
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pdfplumber

from src.counties import COUNTY_FIPS, COUNTY_NAMES
from src.parse_state_pdf import parse_contest_pdf

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW_GEO = RAW / "geo"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
DOCS_DATA = ROOT / "docs" / "data"

HOUSE_2022_PDF = RAW / "2022" / "2022-official-general-results-house.pdf"
HOUSE_2024_PDF = RAW / "2024" / "2024-official-general-results-house.pdf"
NJ11_SPECIAL_PDF = (
    RAW / "2026" / "2026-official-special-general-results-us-house-11cd.pdf"
)
BERGEN_2026_PDF = RAW / "2026" / "county_pdf" / "bergen.pdf"
BERGEN_2025_GOV_PDF = RAW / "2025" / "2025-official-general-results-governor-bergen.pdf"
BERGEN_2024_PRES_PDF = (
    RAW / "2024" / "2024-official-general-results-president-bergen.pdf"
)
BERGEN_2024_SEN_PDF = (
    RAW / "2024" / "2024-official-general-results-us-senate-bergen.pdf"
)

RAW_NJ_CDS_GEOJSON = RAW_GEO / "nj_cds_119_tigerweb.geojson"
RAW_BERGEN_MUNIS_GEOJSON = RAW_GEO / "bergen_munis_njgin.geojson"

HOUSE26_CD_CSV = PROCESSED / "house26_county_district.csv"
HOUSE26_DIST_CSV = PROCESSED / "house26_district_totals.csv"
SEN_VS_HOUSE_CSV = PROCESSED / "sen26_vs_house26_county.csv"
COUNTY_MARGINS_CSV = PROCESSED / "county_margins.csv"

OUT_DISTRICTS_CSV = PROCESSED / "house_districts_2022_2026.csv"
OUT_COUNTY_CD_CSV = PROCESSED / "house_county_district_2022_2026.csv"
OUT_BERGEN_MUNI_CSV = PROCESSED / "bergen_municipal_2024_2026.csv"
OUT_TEANECK_CSV = PROCESSED / "teaneck_precincts_2026.csv"
OUT_CDS_GEOJSON = OUTPUTS / "nj_cds_2026.geojson"
OUT_WEB_CDS_GEOJSON = DOCS_DATA / "nj_cds.geojson"
OUT_BERGEN_GEOJSON = OUTPUTS / "bergen_municipal_2026.geojson"
OUT_WEB_BERGEN_GEOJSON = DOCS_DATA / "bergen_munis.geojson"
OUT_WEB_JSON = DOCS_DATA / "house_story_data.json"

_COUNTY_ALT = "|".join(
    re.escape(c) for c in sorted(COUNTY_NAMES, key=len, reverse=True)
)
_COUNTY_LINE = re.compile(rf"^({_COUNTY_ALT})(?:\s+(.*?))?\s+([\d,]+)$")
_TOTAL_LINE = re.compile(r"^Total\s+([\d,]+)$")
_ADDRESS_TAIL = re.compile(r",\s*[A-Z]{2}\s+\d{5}(-\d{4})?$")
_CD_HEADER = re.compile(
    r"^(First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth)"
    r"\s+Congressional\s+District:",
    re.IGNORECASE,
)
_CD_CONT_LINE = re.compile(r"^(?:[A-Z\s()\-]+)?Counties$")
_PAGE_HEADER = re.compile(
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

_BERGEN_TOTAL_ROW = re.compile(r"^(.+?)\s+Total\s+(\d+)\s+(\d+)\s+([\d.]+)%\s*(.*)$")
_TEANECK_DIST_ROW = re.compile(
    r"^Teaneck\s+(\d+)\s+Total\s+(\d+)\s+(\d+)\s+([\d.]+)%\s*(.*)$"
)

# Clean display names for 2026 House candidates (verified against NJ DOS official list)
HOUSE_2026_CANDIDATES: dict[str, tuple[str, str | None, str]] = {
    "NJ-01": ("Donald Norcross", "Damon Galdo", "Dem hold"),
    "NJ-02": ("Zack Mullock", "Jeff Van Drew", "Dem flip"),
    "NJ-03": ("Herb Conaway", "Michael McGuire", "Dem hold"),
    "NJ-04": ("Rachel Peace", "Chris Smith", "Rep hold"),
    "NJ-05": ("Josh Gottheimer", "Sean Kirrane", "Dem hold"),
    "NJ-06": ("Frank Pallone", "Hillary Herzig", "Dem hold"),
    "NJ-07": ("Rebecca Bennett", "Tom Kean Jr.", "Dem flip"),
    "NJ-08": ("Rob Menendez", None, "Dem hold (uncontested)"),
    "NJ-09": ("Nellie Pou", "Rosie Pino", "Dem hold"),
    "NJ-10": ("LaMonica McIver", "Carmen Bucco", "Dem hold"),
    "NJ-11": ("Analilia Mejia", "Joe Hathaway", "Dem hold"),
    "NJ-12": ("Adam Hamawy", "Gregg Mele", "Dem hold"),
}

# Clean short names for 2024 House matchups
HOUSE_2024_DISPLAY: dict[str, tuple[str, str]] = {
    "NJ-01": ("Donald Norcross", "Teddy Liddell"),
    "NJ-02": ("Joe Salerno", "Jeff Van Drew"),
    "NJ-03": ("Herb Conaway", "Rajesh Mohan"),
    "NJ-04": ("Matthew Jenkins", "Chris Smith"),
    "NJ-05": ("Josh Gottheimer", "Mary Jo Guinchard"),
    "NJ-06": ("Frank Pallone", "Scott Fegler"),
    "NJ-07": ("Sue Altman", "Tom Kean Jr."),
    "NJ-08": ("Rob Menendez", "Anthony Valdes"),
    "NJ-09": ("Nellie Pou", "Billy Prempeh"),
    "NJ-10": ("LaMonica McIver", "Carmen Bucco"),
    "NJ-11": ("Mikie Sherrill", "Joseph Belnome"),
    "NJ-12": ("Bonnie Watson Coleman", "Darius Mayfield"),
}


@dataclass(frozen=True)
class HistoricalDistrict:
    cd: str
    dem_name: str
    rep_name: str
    dem: int
    rep: int
    total: int
    margin: float
    county_votes: dict[str, tuple[int, int, int]]


def _margin(dem: int, rep: int, total: int) -> float:
    return (dem - rep) / total * 100.0 if total > 0 else 0.0


def _as_int(val: Any) -> int:
    return int(val)


def _as_float(val: Any) -> float:
    return float(val)


def _r(val: Any, digits: int = 2) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def parse_njdos_house_pdf(path: Path) -> dict[str, HistoricalDistrict]:
    """Parse an NJ Division of Elections certified U.S. House PDF (2022 or 2024)."""
    with pdfplumber.open(path) as pdf:
        lines = [
            ln.strip()
            for page in pdf.pages
            for ln in (page.extract_text() or "").splitlines()
            if ln.strip()
        ]

    current_cd: str | None = None
    by_cd: dict[str, list[dict[str, Any]]] = {}
    header: list[str] = []
    votes: dict[str, int] = {}
    county_text: list[str] = []
    skip_cd_continuation = False

    for ln in lines:
        if ln.startswith("Candidate Totals for Party"):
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
        if _PAGE_HEADER.match(ln):
            continue
        if m := _TOTAL_LINE.match(ln):
            reported = int(m.group(1).replace(",", ""))
            if current_cd is None:
                raise ValueError(f"{path.name}: Total line before any CD header")
            if not votes:
                sec_sum = sum(int(c["total"]) for c in by_cd[current_cd])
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
            full_hdr = " ".join(header + county_text)
            if re.search(r"\bDemocratic\b", full_hdr, re.IGNORECASE):
                party = "DEM"
            elif re.search(r"\bRepublican\b", full_hdr, re.IGNORECASE):
                party = "REP"
            else:
                party = "OTH"
            first = header[0] if header else ""
            nm_m = re.match(
                r"^(.*?)(?:\s+\(w\)|\s+\*|\s+P\.?\s?O\.?\s+BOX|\s+\d)", first
            )
            name = (nm_m.group(1) if nm_m else first).strip()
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
        if (m := _COUNTY_LINE.match(ln)) and not _ADDRESS_TAIL.search(ln):
            votes[m.group(1)] = int(m.group(3).replace(",", ""))
            if m.group(2):
                county_text.append(m.group(2))
            continue
        header.append(ln)

    if len(by_cd) != 12:
        raise ValueError(f"{path.name}: expected 12 CDs, got {len(by_cd)}")

    out: dict[str, HistoricalDistrict] = {}
    for cd, cands in sorted(by_cd.items()):
        dems = [c for c in cands if c["party"] == "DEM"]
        reps = [c for c in cands if c["party"] == "REP"]
        dem = sum(int(c["total"]) for c in dems)
        rep = sum(int(c["total"]) for c in reps)
        tot = sum(int(c["total"]) for c in cands)
        counties = sorted({cnty for c in cands for cnty in c["votes"]})
        county_votes: dict[str, tuple[int, int, int]] = {}
        for cnty in counties:
            c_d = sum(int(c["votes"].get(cnty, 0)) for c in dems)
            c_r = sum(int(c["votes"].get(cnty, 0)) for c in reps)
            c_t = sum(int(c["votes"].get(cnty, 0)) for c in cands)
            county_votes[cnty] = (c_d, c_r, c_t)
        out[cd] = HistoricalDistrict(
            cd=cd,
            dem_name=str(dems[0]["name"]) if dems else "",
            rep_name=str(reps[0]["name"]) if reps else "",
            dem=dem,
            rep=rep,
            total=tot,
            margin=_margin(dem, rep, tot),
            county_votes=county_votes,
        )
    return out


def parse_nj11_special() -> dict[str, Any]:
    """Parse the certified April 16, 2026 NJ-11 special general election PDF."""
    res = parse_contest_pdf(NJ11_SPECIAL_PDF)
    dems = [c for c in res.candidates if c.party == "DEM"]
    reps = [c for c in res.candidates if c.party == "REP"]
    if len(dems) != 1 or len(reps) != 1:
        raise ValueError("Unexpected candidates in NJ-11 special election PDF")
    dem_total = dems[0].reported_total
    rep_total = reps[0].reported_total
    total = sum(c.reported_total for c in res.candidates)
    by_county: list[dict[str, Any]] = []
    for cnty in ("ESSEX", "MORRIS", "PASSAIC"):
        cd_d = dems[0].county_votes[cnty]
        cd_r = reps[0].county_votes[cnty]
        cd_t = sum(c.county_votes.get(cnty, 0) for c in res.candidates)
        by_county.append(
            {
                "county": cnty.title(),
                "dem": cd_d,
                "rep": cd_r,
                "total": cd_t,
                "margin": _r(_margin(cd_d, cd_r, cd_t)),
            }
        )
    return {
        "date": "2026-04-16",
        "dem_candidate": "Analilia Mejia",
        "rep_candidate": "Joe Hathaway",
        "dem": dem_total,
        "rep": rep_total,
        "total": total,
        "margin": _r(_margin(dem_total, rep_total, total)),
        "by_county": by_county,
    }


def _is_bergen_precinct_row(prefix: str) -> bool:
    p = prefix.strip()
    if p == "Contest":
        return False
    if p.endswith(("Provisional", "Mail-In")):
        return True
    return bool(
        re.search(
            r"(?:\s+\d+|\s+W-?\d+\s+D-?\d+|\s+W-\d+|\s+D-\d+|\s+Ward\s+\d+|\s+Dist\.?\s*\d+)$",
            p,
            re.IGNORECASE,
        )
    )


def _norm_bergen_muni_njdos(raw: str) -> str:
    s = raw.strip()
    if s == "ClosterBoro":
        return "Closter"
    s = re.sub(
        r"\s*(?:Boro(?:ugh)?|City|Twp\.?|Township|Village)\s*$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    if s.lower() in ("teter", "teterboro"):
        return "Teterboro"
    if s.lower() in (
        "washington",
        "washington twp",
        "washington township",
        "township of washington",
    ):
        return "Township of Washington"
    return s


def _norm_bergen_muni_njgin(label: str) -> str:
    s = re.sub(
        r"\s+(?:Borough|Boro|City|Township|Twp\.?|Village)$",
        "",
        label.strip(),
        flags=re.IGNORECASE,
    ).strip()
    if s.lower() == "washington":
        return "Township of Washington"
    return s


def parse_bergen_njdos_pdf(
    path: Path, expected_cols: int
) -> dict[str, tuple[int, int, int]]:
    """Parse an NJ DOS certified Bergen County municipal PDF (DEM, REP, total)."""
    out: dict[str, tuple[int, int, int]] = {}
    num_pat = r"((?:\d[\d,]*\s*){" + str(expected_cols) + r"})"
    row_re = re.compile(r"^([A-Za-z][A-Za-z.\-\s']+?)\s+" + num_pat + r"$")
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for ln in (page.extract_text() or "").splitlines():
                ln = ln.strip()
                if not ln or ln.startswith(
                    ("COUNTY TOTAL", "Total", "Federal", "Overseas", "MUNICIPALITIES")
                ):
                    continue
                m = row_re.match(ln)
                if not m:
                    continue
                raw_name, nums_str = m.groups()
                if "NJDOE" in raw_name or "Page" in raw_name:
                    continue
                nums = [
                    int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", nums_str)
                ]
                if len(nums) != expected_cols:
                    continue
                nm = _norm_bergen_muni_njdos(raw_name)
                if nm.lower().startswith("total") or nm == "County Total":
                    continue
                out[nm] = (nums[0], nums[1], sum(nums))
    if len(out) != 70:
        raise ValueError(f"{path.name}: expected 70 Bergen munis, got {len(out)}")
    return out


def parse_bergen_2026_pdf(
    path: Path,
) -> tuple[
    dict[str, dict[str, list[int]]],
    dict[str, list[int]],
    dict[str, dict[int, list[int]]],
]:
    """Single-pass extraction of Bergen 2026 municipal totals & Teaneck precincts.

    Reads pages 1–226 covering U.S. Senate, U.S. House (NJ-05 & NJ-09), and
    County Executive, returning (municipal_by_contest, contest_totals, teaneck_by_contest).
    """
    munis: dict[str, dict[str, list[int]]] = {
        "senate": {},
        "NJ-05": {},
        "NJ-09": {},
        "county_exec": {},
    }
    contest_totals: dict[str, list[int]] = {}
    teaneck: dict[str, dict[int, list[int]]] = {
        "senate": {},
        "NJ-05": {},
        "county_exec": {},
    }

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages[:230]:
            txt = page.extract_text() or ""
            lines = txt.splitlines()
            if not lines:
                continue
            h0 = lines[0]
            h1 = lines[1] if len(lines) > 1 else ""
            if "UNITED STATES SENATOR" in h0:
                key = "senate"
            elif "MEMBER OF THE HOUSE OF REPRESENTATIVES" in h0:
                if "5TH" in h1:
                    key = "NJ-05"
                elif "9TH" in h1:
                    key = "NJ-09"
                else:
                    continue
            elif "COUNTY EXECUTIVE" in h0:
                key = "county_exec"
            elif "COUNTY CLERK" in h0:
                break
            else:
                continue

            for ln in lines:
                s = ln.strip()
                if key in teaneck and s.startswith("Teaneck "):
                    tm = _TEANECK_DIST_ROW.match(s)
                    if tm:
                        dist = int(tm.group(1))
                        reg, cast = int(tm.group(2)), int(tm.group(3))
                        nums = [int(x) for x in re.findall(r"\d+", tm.group(5))]
                        teaneck[key][dist] = [reg, cast, *nums]
                        continue
                m = _BERGEN_TOTAL_ROW.match(s)
                if not m:
                    continue
                name, reg_s, cast_s, _, rest = m.groups()
                name = name.strip()
                if _is_bergen_precinct_row(name):
                    continue
                nums = [int(x) for x in re.findall(r"\d+", rest)]
                vals = [int(reg_s), int(cast_s), *nums]
                if name == "Contest":
                    contest_totals[key] = vals
                else:
                    munis[key][name] = vals

    # Strict 100% reconciliation against official Contest Totals
    expected_counts = {"senate": 70, "NJ-05": 47, "NJ-09": 24, "county_exec": 70}
    for key, exp_n in expected_counts.items():
        if len(munis[key]) != exp_n:
            raise ValueError(
                f"Bergen {key}: expected {exp_n} munis, got {len(munis[key])}"
            )
        ct = contest_totals[key]
        for idx, lbl in (
            (0, "reg"),
            (1, "cast"),
            (2, "rep"),
            (3, "dem"),
            (-1, "total"),
        ):
            got = sum(v[idx] for v in munis[key].values())
            if got != ct[idx]:
                raise ValueError(
                    f"Bergen {key} {lbl} mismatch: sum {got} != contest total {ct[idx]}"
                )

    for key in ("senate", "NJ-05", "county_exec"):
        if len(teaneck[key]) != 23:
            raise ValueError(
                f"Teaneck {key}: expected 23 districts, got {len(teaneck[key])}"
            )

    return munis, contest_totals, teaneck


def build_bergen_tables(
    munis: dict[str, dict[str, list[int]]],
    teaneck: dict[str, dict[int, list[int]]],
    njgin_geo: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine Bergen 2026 municipal data with 2024/2025 baselines and NJGIN codes."""
    gov25 = parse_bergen_njdos_pdf(BERGEN_2025_GOV_PDF, 4)
    pres24 = parse_bergen_njdos_pdf(BERGEN_2024_PRES_PDF, 9)
    sen24 = parse_bergen_njdos_pdf(BERGEN_2024_SEN_PDF, 6)

    code_by_name: dict[str, str] = {}
    label_by_name: dict[str, str] = {}
    for feat in njgin_geo["features"]:
        props = feat["properties"]
        norm = _norm_bergen_muni_njgin(str(props["MUN_LABEL"]))
        code_by_name[norm] = str(props["MUN_CODE"])
        label_by_name[norm] = str(props["MUN_LABEL"])

    sen = munis["senate"]
    h5 = munis["NJ-05"]
    h9 = munis["NJ-09"]
    cex = munis["county_exec"]

    if set(sen) != set(code_by_name):
        raise ValueError(
            f"Bergen muni mismatch: pdf-geo={set(sen) - set(code_by_name)}, "
            f"geo-pdf={set(code_by_name) - set(sen)}"
        )

    muni_rows: list[dict[str, Any]] = []
    for name in sorted(sen):
        s_reg, s_cast, s_rep, s_dem, s_tot = (
            sen[name][0],
            sen[name][1],
            sen[name][2],
            sen[name][3],
            sen[name][-1],
        )
        e_rep, e_dem, e_tot = cex[name][2], cex[name][3], cex[name][-1]
        in5, in9 = name in h5, name in h9
        cd = "NJ-05+09" if (in5 and in9) else ("NJ-05" if in5 else "NJ-09")
        h_rep = (h5[name][2] if in5 else 0) + (h9[name][2] if in9 else 0)
        h_dem = (h5[name][3] if in5 else 0) + (h9[name][3] if in9 else 0)
        h_tot = (h5[name][-1] if in5 else 0) + (h9[name][-1] if in9 else 0)

        s_m = _margin(s_dem, s_rep, s_tot)
        h_m = _margin(h_dem, h_rep, h_tot)
        e_m = _margin(e_dem, e_rep, e_tot)

        p24_d, p24_r, p24_t = pres24[name]
        s24_d, s24_r, s24_t = sen24[name]
        g25_d, g25_r, g25_t = gov25[name]
        p24_m = _margin(p24_d, p24_r, p24_t)
        s24_m = _margin(s24_d, s24_r, s24_t)
        g25_m = _margin(g25_d, g25_r, g25_t)

        muni_rows.append(
            {
                "mun_code": code_by_name[name],
                "municipality": name,
                "mun_label": label_by_name[name],
                "cd": cd,
                "reg26": s_reg,
                "cast26": s_cast,
                "turnout26_pct": s_cast / s_reg * 100.0 if s_reg else 0.0,
                "sen26_dem": s_dem,
                "sen26_rep": s_rep,
                "sen26_total": s_tot,
                "sen26_margin": s_m,
                "house26_dem": h_dem,
                "house26_rep": h_rep,
                "house26_total": h_tot,
                "house26_margin": h_m,
                "exec26_dem": e_dem,
                "exec26_rep": e_rep,
                "exec26_total": e_tot,
                "exec26_margin": e_m,
                "sen_minus_house_margin": s_m - h_m,
                "sen_minus_exec_margin": s_m - e_m,
                "house_minus_exec_margin": h_m - e_m,
                "sen_minus_house_dem": s_dem - h_dem,
                "sen_minus_house_rep": s_rep - h_rep,
                "house_minus_sen_total": h_tot - s_tot,
                "pres24_dem": p24_d,
                "pres24_rep": p24_r,
                "pres24_total": p24_t,
                "pres24_margin": p24_m,
                "sen24_dem": s24_d,
                "sen24_rep": s24_r,
                "sen24_total": s24_t,
                "sen24_margin": s24_m,
                "gov25_dem": g25_d,
                "gov25_rep": g25_r,
                "gov25_total": g25_t,
                "gov25_margin": g25_m,
                "swing_gov25_to_sen26": s_m - g25_m,
                "swing_gov25_to_house26": h_m - g25_m,
            }
        )

    muni_df = pd.DataFrame(muni_rows).sort_values("mun_code").reset_index(drop=True)

    # Teaneck 23 precincts
    t_rows: list[dict[str, Any]] = []
    for dist in range(1, 24):
        s = teaneck["senate"][dist]
        h = teaneck["NJ-05"][dist]
        e = teaneck["county_exec"][dist]
        s_reg, s_cast, s_rep, s_dem, s_tot = s[0], s[1], s[2], s[3], s[-1]
        h_rep, h_dem, h_tot = h[2], h[3], h[-1]
        e_rep, e_dem, e_tot = e[2], e[3], e[-1]
        s_m = _margin(s_dem, s_rep, s_tot)
        h_m = _margin(h_dem, h_rep, h_tot)
        e_m = _margin(e_dem, e_rep, e_tot)
        t_rows.append(
            {
                "district": dist,
                "label": f"District {dist}",
                "reg26": s_reg,
                "cast26": s_cast,
                "sen26_dem": s_dem,
                "sen26_rep": s_rep,
                "sen26_total": s_tot,
                "sen26_margin": s_m,
                "house26_dem": h_dem,
                "house26_rep": h_rep,
                "house26_total": h_tot,
                "house26_margin": h_m,
                "exec26_dem": e_dem,
                "exec26_rep": e_rep,
                "exec26_total": e_tot,
                "exec26_margin": e_m,
                "sen_minus_house_margin": s_m - h_m,
                "sen_minus_exec_margin": s_m - e_m,
                "sen_minus_house_dem": s_dem - h_dem,
                "sen_minus_house_rep": s_rep - h_rep,
                "house_minus_sen_total": h_tot - s_tot,
            }
        )
    teaneck_df = pd.DataFrame(t_rows).sort_values("district").reset_index(drop=True)
    return muni_df, teaneck_df


def build_house_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine 2022, 2024, and 2026 U.S. House district and county-district tables."""
    h22 = parse_njdos_house_pdf(HOUSE_2022_PDF)
    h24 = parse_njdos_house_pdf(HOUSE_2024_PDF)
    h26_dist = pd.read_csv(HOUSE26_DIST_CSV).set_index("cd")
    h26_cd = pd.read_csv(HOUSE26_CD_CSV)

    dist_rows: list[dict[str, Any]] = []
    for cd in sorted(h24):
        d22 = h22[cd]
        d24 = h24[cd]
        r26 = h26_dist.loc[cd]
        contested = bool(r26["contested"])
        m26 = _as_float(r26["margin"]) if contested else np.nan
        dem26_name, rep26_name, outcome = HOUSE_2026_CANDIDATES[cd]
        dem24_name, rep24_name = HOUSE_2024_DISPLAY[cd]
        flipped = contested and (d24.margin < 0.0) and (m26 > 0.0)
        winner24 = "D" if d24.margin > 0 else "R"
        winner26 = "D" if (not contested or m26 > 0) else "R"
        dist_rows.append(
            {
                "cd": cd,
                "contested_2026": contested,
                "counties": str(r26["counties"]),
                "dem26_name": dem26_name,
                "rep26_name": rep26_name or "",
                "dem24_name": dem24_name,
                "rep24_name": rep24_name,
                "outcome_2026": outcome,
                "winner_2024": winner24,
                "winner_2026": winner26,
                "flipped_2026": flipped,
                "house22_dem": d22.dem,
                "house22_rep": d22.rep,
                "house22_total": d22.total,
                "house22_margin": d22.margin,
                "house24_dem": d24.dem,
                "house24_rep": d24.rep,
                "house24_total": d24.total,
                "house24_margin": d24.margin,
                "house26_dem": _as_int(r26["dem"]),
                "house26_rep": _as_int(r26["rep"]),
                "house26_total": _as_int(r26["total"]),
                "house26_margin": m26,
                "house26_dem_share_pct": _as_float(r26["dem_share_pct"]),
                "swing_house24_to_house26": m26 - d24.margin if contested else np.nan,
                "swing_house22_to_house26": m26 - d22.margin if contested else np.nan,
            }
        )
    dist_df = pd.DataFrame(dist_rows).sort_values("cd").reset_index(drop=True)

    # County x CD table (41 pairs)
    ccd_rows: list[dict[str, Any]] = []
    for _, row in h26_cd.iterrows():
        cd = str(row["cd"])
        county = str(row["county"])
        contested = bool(row["contested"])
        d22_d, d22_r, d22_t = h22[cd].county_votes[county]
        d24_d, d24_r, d24_t = h24[cd].county_votes[county]
        m22 = _margin(d22_d, d22_r, d22_t)
        m24 = _margin(d24_d, d24_r, d24_t)
        m26 = float(row["margin"]) if contested else np.nan
        ccd_rows.append(
            {
                "cd": cd,
                "county": county,
                "fips": str(COUNTY_FIPS[county]),
                "contested_2026": contested,
                "house22_dem": d22_d,
                "house22_rep": d22_r,
                "house22_total": d22_t,
                "house22_margin": m22,
                "house24_dem": d24_d,
                "house24_rep": d24_r,
                "house24_total": d24_t,
                "house24_margin": m24,
                "house26_dem": int(row["dem"]),
                "house26_rep": int(row["rep"]),
                "house26_total": int(row["total"]),
                "house26_margin": m26,
                "swing_house24_to_house26": m26 - m24 if contested else np.nan,
                "swing_house22_to_house26": m26 - m22 if contested else np.nan,
            }
        )
    ccd_df = pd.DataFrame(ccd_rows).sort_values(["cd", "county"]).reset_index(drop=True)
    return dist_df, ccd_df


def build_geojson_layers(
    dist_df: pd.DataFrame,
    muni_df: pd.DataFrame,
    raw_cds_geo: dict[str, Any],
    raw_bergen_geo: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Join metrics onto the 12-CD GeoJSON and 70-municipality Bergen GeoJSON."""
    dist_by_cd = dist_df.set_index("cd")
    cd_features: list[dict[str, Any]] = []
    for feat in raw_cds_geo["features"]:
        props = feat["properties"]
        cd_num = int(str(props["CD119"]))
        cd = f"NJ-{cd_num:02d}"
        r = dist_by_cd.loc[cd]
        cont = bool(r["contested_2026"])
        cd_features.append(
            {
                "type": "Feature",
                "properties": {
                    "cd": cd,
                    "n": cd_num,
                    "cont": cont,
                    "flip": bool(r["flipped_2026"]),
                    "out": str(r["outcome_2026"]),
                    "d26": str(r["dem26_name"]),
                    "r26": str(r["rep26_name"]) if cont else None,
                    "m22": _r(r["house22_margin"]),
                    "m24": _r(r["house24_margin"]),
                    "m26": _r(r["house26_margin"]) if cont else None,
                    "ds26": _r(r["house26_dem_share_pct"]),
                    "sw24": _r(r["swing_house24_to_house26"]) if cont else None,
                    "sw22": _r(r["swing_house22_to_house26"]) if cont else None,
                    "t26": _as_int(r["house26_total"]),
                    "lat": round(float(props["CENTLAT"]), 4),
                    "lon": round(float(props["CENTLON"]), 4),
                },
                "geometry": feat["geometry"],
            }
        )
    cd_features.sort(key=lambda f: int(f["properties"]["n"]))
    cds_geojson = {"type": "FeatureCollection", "features": cd_features}

    muni_by_code = muni_df.set_index("mun_code")
    muni_features: list[dict[str, Any]] = []
    for feat in raw_bergen_geo["features"]:
        props = feat["properties"]
        code = str(props["MUN_CODE"])
        r = muni_by_code.loc[code]
        muni_features.append(
            {
                "type": "Feature",
                "properties": {
                    "code": code,
                    "m": str(r["municipality"]),
                    "cd": str(r["cd"]),
                    "sm": _r(r["sen26_margin"]),
                    "hm": _r(r["house26_margin"]),
                    "em": _r(r["exec26_margin"]),
                    "gap": _r(r["sen_minus_house_margin"]),
                    "seg": _r(r["sen_minus_exec_margin"]),
                    "g25": _r(r["gov25_margin"]),
                    "p24": _r(r["pres24_margin"]),
                    "s24": _r(r["sen24_margin"]),
                    "sw_s": _r(r["swing_gov25_to_sen26"]),
                    "sw_h": _r(r["swing_gov25_to_house26"]),
                    "st": _as_int(r["sen26_total"]),
                    "ht": _as_int(r["house26_total"]),
                    "dd": _as_int(r["sen_minus_house_dem"]),
                    "rd": _as_int(r["sen_minus_house_rep"]),
                },
                "geometry": feat["geometry"],
            }
        )
    muni_features.sort(key=lambda f: str(f["properties"]["m"]))
    bergen_geojson = {"type": "FeatureCollection", "features": muni_features}
    return cds_geojson, bergen_geojson


def build_web_payload(
    dist_df: pd.DataFrame,
    ccd_df: pd.DataFrame,
    muni_df: pd.DataFrame,
    teaneck_df: pd.DataFrame,
    nj11_special: dict[str, Any],
) -> dict[str, Any]:
    """Build the compact JSON bundle consumed by docs/house-map.html."""
    svh = pd.read_csv(SEN_VS_HOUSE_CSV).set_index("county")
    margins = pd.read_csv(COUNTY_MARGINS_CSV).set_index("county")

    # 2024 county-level House margins for all 18 contested 2026 counties
    h24_by_county = ccd_df.groupby("county")[
        ["house24_dem", "house24_rep", "house24_total"]
    ].sum()

    counties_18: list[dict[str, Any]] = []
    contested_26 = svh[~svh["has_uncontested_cd"]].sort_values(
        "sen_minus_house_margin", ascending=True
    )
    for county, r in contested_26.iterrows():
        c = str(county)
        h24_row = h24_by_county.loc[c]
        h24_m = _margin(
            _as_int(h24_row["house24_dem"]),
            _as_int(h24_row["house24_rep"]),
            _as_int(h24_row["house24_total"]),
        )
        s24_m = _margin(
            _as_int(margins.loc[c, "sen24_dem"]),
            _as_int(margins.loc[c, "sen24_rep"]),
            _as_int(margins.loc[c, "sen24_total"]),
        )
        counties_18.append(
            {
                "county": c.title(),
                "cds": str(r["cds"]),
                "in_nj05": "NJ-05" in str(r["cds"]),
                "gov25": _r(r["gov25_margin"]),
                "sen26": _r(r["sen26_margin"]),
                "house26": _r(r["house26_margin"]),
                "gap26": _r(r["sen_minus_house_margin"]),
                "sen24": _r(s24_m),
                "house24": _r(h24_m),
                "gap24": _r(s24_m - h24_m),
                "d_diff26": int(r["sen_minus_house_dem"]),
                "r_diff26": int(r["sen_minus_house_rep"]),
                "sw25_sen": _r(r["swing_gov25_to_sen26"]),
                "sw25_house": _r(r["swing_gov25_to_house26"]),
            }
        )

    # Districts with per-county breakdowns
    districts_payload: list[dict[str, Any]] = []
    for _, r in dist_df.iterrows():
        cd = str(r["cd"])
        cont = bool(r["contested_2026"])
        sub_c = ccd_df[ccd_df["cd"] == cd].sort_values("house26_total", ascending=False)
        c_list = [
            {
                "county": str(cr["county"]).title(),
                "m22": _r(cr["house22_margin"]),
                "m24": _r(cr["house24_margin"]),
                "m26": _r(cr["house26_margin"]) if cont else None,
                "sw24_26": _r(cr["swing_house24_to_house26"]) if cont else None,
                "sw22_26": _r(cr["swing_house22_to_house26"]) if cont else None,
                "d26": int(cr["house26_dem"]),
                "r26": int(cr["house26_rep"]),
                "t26": int(cr["house26_total"]),
                "t24": int(cr["house24_total"]),
            }
            for _, cr in sub_c.iterrows()
        ]
        districts_payload.append(
            {
                "cd": cd,
                "contested": cont,
                "flipped": bool(r["flipped_2026"]),
                "outcome": str(r["outcome_2026"]),
                "winner24": str(r["winner_2024"]),
                "winner26": str(r["winner_2026"]),
                "counties_label": str(r["counties"]),
                "dem26_name": str(r["dem26_name"]),
                "rep26_name": str(r["rep26_name"]) if cont else None,
                "dem24_name": str(r["dem24_name"]),
                "rep24_name": str(r["rep24_name"]),
                "m22": _r(r["house22_margin"]),
                "m24": _r(r["house24_margin"]),
                "m26": _r(r["house26_margin"]) if cont else None,
                "dem_share26": _r(r["house26_dem_share_pct"]),
                "sw24_26": _r(r["swing_house24_to_house26"]) if cont else None,
                "sw22_26": _r(r["swing_house22_to_house26"]) if cont else None,
                "d26": int(r["house26_dem"]),
                "r26": int(r["house26_rep"]),
                "t26": int(r["house26_total"]),
                "t24": int(r["house24_total"]),
                "t22": int(r["house22_total"]),
                "counties": c_list,
            }
        )

    # Bergen CD aggregates (NJ-05 46 towns vs NJ-09 23 towns vs Maywood split)
    def _agg_bergen(sub: pd.DataFrame, label: str) -> dict[str, Any]:
        sd, sr, st = (
            int(sub["sen26_dem"].sum()),
            int(sub["sen26_rep"].sum()),
            int(sub["sen26_total"].sum()),
        )
        hd, hr, ht = (
            int(sub["house26_dem"].sum()),
            int(sub["house26_rep"].sum()),
            int(sub["house26_total"].sum()),
        )
        ed, er, et = (
            int(sub["exec26_dem"].sum()),
            int(sub["exec26_rep"].sum()),
            int(sub["exec26_total"].sum()),
        )
        gd, gr, gt = (
            int(sub["gov25_dem"].sum()),
            int(sub["gov25_rep"].sum()),
            int(sub["gov25_total"].sum()),
        )
        sm, hm, em, gm = (
            _margin(sd, sr, st),
            _margin(hd, hr, ht),
            _margin(ed, er, et),
            _margin(gd, gr, gt),
        )
        return {
            "label": label,
            "towns": len(sub),
            "sen26": _r(sm),
            "house26": _r(hm),
            "exec26": _r(em),
            "gov25": _r(gm),
            "gap": _r(sm - hm),
            "sen_minus_exec": _r(sm - em),
            "house_minus_exec": _r(hm - em),
            "sw25_sen": _r(sm - gm),
            "sw25_house": _r(hm - gm),
            "d_diff": sd - hd,
            "r_diff": sr - hr,
            "sen_total": st,
            "house_total": ht,
        }

    bergen_all = _agg_bergen(muni_df, "All Bergen County")
    bergen_nj05 = _agg_bergen(
        muni_df[muni_df["cd"] == "NJ-05"], "NJ-05 Towns (Gottheimer)"
    )
    bergen_nj09 = _agg_bergen(muni_df[muni_df["cd"] == "NJ-09"], "NJ-09 Towns (Pou)")
    bergen_split = _agg_bergen(
        muni_df[muni_df["cd"] == "NJ-05+09"], "Split Town (Maywood)"
    )

    bergen_munis_payload = [
        {
            "code": str(r["mun_code"]),
            "m": str(r["municipality"]),
            "cd": str(r["cd"]),
            "p24": _r(r["pres24_margin"]),
            "s24": _r(r["sen24_margin"]),
            "g25": _r(r["gov25_margin"]),
            "sm": _r(r["sen26_margin"]),
            "hm": _r(r["house26_margin"]),
            "em": _r(r["exec26_margin"]),
            "gap": _r(r["sen_minus_house_margin"]),
            "seg": _r(r["sen_minus_exec_margin"]),
            "sw_s": _r(r["swing_gov25_to_sen26"]),
            "sw_h": _r(r["swing_gov25_to_house26"]),
            "sd": int(r["sen26_dem"]),
            "sr": int(r["sen26_rep"]),
            "st": int(r["sen26_total"]),
            "hd": int(r["house26_dem"]),
            "hr": int(r["house26_rep"]),
            "ht": int(r["house26_total"]),
            "ed": int(r["exec26_dem"]),
            "er": int(r["exec26_rep"]),
            "et": int(r["exec26_total"]),
            "dd": int(r["sen_minus_house_dem"]),
            "rd": int(r["sen_minus_house_rep"]),
        }
        for _, r in muni_df.sort_values("sen_minus_house_margin").iterrows()
    ]

    teaneck_payload = [
        {
            "d": int(r["district"]),
            "label": str(r["label"]),
            "sm": _r(r["sen26_margin"]),
            "hm": _r(r["house26_margin"]),
            "em": _r(r["exec26_margin"]),
            "gap": _r(r["sen_minus_house_margin"]),
            "seg": _r(r["sen_minus_exec_margin"]),
            "sd": int(r["sen26_dem"]),
            "sr": int(r["sen26_rep"]),
            "st": int(r["sen26_total"]),
            "hd": int(r["house26_dem"]),
            "hr": int(r["house26_rep"]),
            "ht": int(r["house26_total"]),
            "ed": int(r["exec26_dem"]),
            "er": int(r["exec26_rep"]),
            "et": int(r["exec26_total"]),
            "roll": int(r["house_minus_sen_total"]),
        }
        for _, r in teaneck_df.sort_values("sen_minus_house_margin").iterrows()
    ]

    cont_11 = dist_df[dist_df["contested_2026"]]
    h26_11_m = _margin(
        int(cont_11["house26_dem"].sum()),
        int(cont_11["house26_rep"].sum()),
        int(cont_11["house26_total"].sum()),
    )
    h24_11_m = _margin(
        int(cont_11["house24_dem"].sum()),
        int(cont_11["house24_rep"].sum()),
        int(cont_11["house24_total"].sum()),
    )
    h22_11_m = _margin(
        int(cont_11["house22_dem"].sum()),
        int(cont_11["house22_rep"].sum()),
        int(cont_11["house22_total"].sum()),
    )

    return {
        "meta": {
            "delegation_2022": "9D–3R",
            "delegation_2024": "9D–3R",
            "delegation_2026": "11D–1R",
            "flipped_cds": ["NJ-07", "NJ-02"],
            "lone_gop_cd": "NJ-04",
            "uncontested_cd": "NJ-08",
            "contested_11_margin_2026": _r(h26_11_m),
            "contested_11_margin_2024": _r(h24_11_m),
            "contested_11_margin_2022": _r(h22_11_m),
            "contested_11_swing_24_26": _r(h26_11_m - h24_11_m),
            "contested_11_swing_22_26": _r(h26_11_m - h22_11_m),
            "total_house_votes_2026": int(dist_df["house26_total"].sum()),
            "bergen_nj05_share_d_diff_pct": _r(
                bergen_nj05["d_diff"] / bergen_all["d_diff"] * 100.0, 1
            ),
            "bergen_nj05_share_r_diff_pct": _r(
                bergen_nj05["r_diff"] / bergen_all["r_diff"] * 100.0, 1
            ),
        },
        "districts": districts_payload,
        "nj11_special": nj11_special,
        "counties_18": counties_18,
        "bergen_groups": [bergen_all, bergen_nj05, bergen_nj09, bergen_split],
        "bergen_munis": bergen_munis_payload,
        "teaneck_precincts": teaneck_payload,
    }


def build_all() -> dict[str, Any]:
    """Run the full Story 03 pipeline and write all processed CSVs, GeoJSONs, and web JSON."""
    dist_df, ccd_df = build_house_tables()
    nj11_special = parse_nj11_special()
    raw_cds_geo: dict[str, Any] = json.loads(
        RAW_NJ_CDS_GEOJSON.read_text(encoding="utf-8")
    )
    raw_bergen_geo: dict[str, Any] = json.loads(
        RAW_BERGEN_MUNIS_GEOJSON.read_text(encoding="utf-8")
    )

    munis_26, _, teaneck_26 = parse_bergen_2026_pdf(BERGEN_2026_PDF)
    muni_df, teaneck_df = build_bergen_tables(munis_26, teaneck_26, raw_bergen_geo)
    cds_geo, bergen_geo = build_geojson_layers(
        dist_df, muni_df, raw_cds_geo, raw_bergen_geo
    )
    payload = build_web_payload(dist_df, ccd_df, muni_df, teaneck_df, nj11_special)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    DOCS_DATA.mkdir(parents=True, exist_ok=True)

    dist_df.to_csv(OUT_DISTRICTS_CSV, index=False, float_format="%.2f")
    ccd_df.to_csv(OUT_COUNTY_CD_CSV, index=False, float_format="%.2f")
    muni_df.to_csv(OUT_BERGEN_MUNI_CSV, index=False, float_format="%.2f")
    teaneck_df.to_csv(OUT_TEANECK_CSV, index=False, float_format="%.2f")

    cds_text = json.dumps(cds_geo, separators=(",", ":"))
    OUT_CDS_GEOJSON.write_text(cds_text, encoding="utf-8")
    OUT_WEB_CDS_GEOJSON.write_text(cds_text, encoding="utf-8")

    bergen_text = json.dumps(bergen_geo, separators=(",", ":"))
    OUT_BERGEN_GEOJSON.write_text(bergen_text, encoding="utf-8")
    OUT_WEB_BERGEN_GEOJSON.write_text(bergen_text, encoding="utf-8")

    OUT_WEB_JSON.write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )
    logger.info(
        "wrote Story 03 outputs (%d districts, %d county-cd pairs, %d Bergen munis, %d Teaneck precincts)",
        len(dist_df),
        len(ccd_df),
        len(muni_df),
        len(teaneck_df),
    )
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_all()


if __name__ == "__main__":
    main()
