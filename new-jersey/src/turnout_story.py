"""Build Story 04 ("Who Stayed Home vs. Who Changed Their Mind") datasets and web JSON.

Combines four official datasets across all 21 New Jersey counties:
1. Official NJ Division of Elections General Election Turnout PDFs (2020, 2021, 2024, 2025)
   plus 2026 official ballots cast (from NJ Periodic Reports, Clarity ``sum.json``, and
   county summary PDFs) and candidate retention ratios from ``county_margins.csv``.
2. Official NJ Division of Elections SVRS Statewide Voter Registration by County & Party
   (Nov 2021, Nov 2024, Nov 2025, Nov 2026) compared against election margins.
3. Official NJ Periodic Election Reporting PDFs (all 21 counties, Nov 18–19, 2026) for
   Early Voting, Election Day, Vote-by-Mail, and Provisional ballot shares—with Hudson
   County's cumulative-in-EDay periodic PDF quirk corrected via Hudson's official Clarity
   ``detailxml.zip``.
4. Official 2026 candidate-level U.S. Senate returns broken down by vote method across
   10 counties spanning all 6 NJ archetypes (~42% of statewide voters): 7 Clarity ENR
   ``detailxml.zip`` counties (Atlantic, Burlington, Cape May, Essex, Hudson, Mercer, Ocean)
   plus 3 official county summary PDFs (Camden, Hunterdon, Salem).

Outputs:
- ``data/processed/county_turnout_2020_2026.csv``
- ``data/processed/county_registration_2021_2026.csv``
- ``data/processed/county_vote_methods_2026.csv``
- ``data/processed/sen26_by_vote_method_10counties.csv``
- ``docs/data/turnout_story_data.json``

Run: uv run python -m src.turnout_story
"""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pdfplumber

from src.counties import COUNTY_FIPS, COUNTY_NAMES
from src.county_2026 import AGGREGATE_WRITE_IN, BALLOT_CANDIDATE
from src.two_stage_story import ARCHETYPES

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DOCS_DATA = ROOT / "docs" / "data"

REG_DIR = RAW / "registration"
TURNOUT_DIR = RAW / "turnout"
PERIODIC_DIR = RAW / "2026" / "periodic"
CLARITY_DIR = RAW / "2026" / "clarity"
PDF_DIR = RAW / "2026" / "county_pdf"

COUNTY_MARGINS_CSV = PROCESSED / "county_margins.csv"
SEN_VS_HOUSE_CSV = PROCESSED / "sen26_vs_house26_county.csv"

OUT_TURNOUT_CSV = PROCESSED / "county_turnout_2020_2026.csv"
OUT_REG_CSV = PROCESSED / "county_registration_2021_2026.csv"
OUT_METHODS_CSV = PROCESSED / "county_vote_methods_2026.csv"
OUT_METHOD_MARGINS_CSV = PROCESSED / "sen26_by_vote_method_10counties.csv"
OUT_WEB_JSON = DOCS_DATA / "turnout_story_data.json"

_COUNTY_ALT = "|".join(
    re.escape(c) for c in sorted(COUNTY_NAMES, key=len, reverse=True)
)
_REG_ROW = re.compile(
    rf"^({_COUNTY_ALT})\s+((?:[\d,]+\s+){{10}}[\d,]+)$", re.IGNORECASE
)
_TURN_ROW = re.compile(
    rf"^({_COUNTY_ALT})\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+(\d+)%\s+([\d,]+)$",
    re.IGNORECASE,
)

PERIODIC_FILES: dict[str, str] = {
    "ATLANTIC": "2026-1118-atlantic-periodic-report.pdf",
    "BERGEN": "2026-1118-bergen-periodic-report.pdf",
    "BURLINGTON": "2026-1118-burlington-periodic-report.pdf",
    "CAMDEN": "2026-1118-camden-periodic-report.pdf",
    "CAPE MAY": "2026-1118-capemay-periodic-report.pdf",
    "CUMBERLAND": "2026-1118-cumberland-periodic-report.pdf",
    "ESSEX": "2026-1118-essex-periodic-report.pdf",
    "GLOUCESTER": "2026-1118-gloucester-periodic-report.pdf",
    "HUDSON": "2026-1118-hudson-periodic-report.pdf",
    "HUNTERDON": "2026-1118-hunterdon-periodic-report.pdf",
    "MERCER": "2026-1118-mercer-periodic-report.pdf",
    "MIDDLESEX": "2026-1118-middlesex-periodic-report.pdf",
    "MONMOUTH": "2026-1118-monmouth-periodic-report.pdf",
    "MORRIS": "2026-1118-morris-periodic-report.pdf",
    "OCEAN": "2026-1118-ocean-periodic-report.pdf",
    "PASSAIC": "2026-1118-passaic-periodic-report.pdf",
    "SALEM": "2026-1118-salem-periodic-report.pdf",
    "SOMERSET": "2026-1118-somerset-periodic-report.pdf",
    "SUSSEX": "2026-1118-sussex-periodic-report.pdf",
    "UNION": "2026-1118-union-periodic-report.pdf",
    "WARREN": "2026-1119-warren-periodic-report.pdf",
}

ARCHETYPE_BY_COUNTY: dict[str, tuple[str, str, str]] = {
    county: (a.key, a.label, a.color) for a in ARCHETYPES for county in a.counties
}


def _as_int(val: Any) -> int:
    return int(val)


def _as_float(val: Any) -> float:
    return float(val)


def _r(val: Any, digits: int = 2) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def _margin(dem: int, rep: int, total: int) -> float:
    return (dem - rep) / total * 100.0 if total > 0 else 0.0


def _corr(x: pd.Series[Any], y: pd.Series[Any]) -> dict[str, float]:
    xv = x.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    r = float(np.corrcoef(xv, yv)[0, 1])
    slope, intercept = np.polyfit(xv, yv, 1)
    return {
        "r": round(r, 3),
        "r2": round(r * r, 3),
        "slope": round(float(slope), 3),
        "intercept": round(float(intercept), 3),
    }


def parse_registration_pdf(year: int) -> pd.DataFrame:
    """Parse an NJ DOS SVRS Statewide Voter Registration Summary by County PDF."""
    path = REG_DIR / f"{year}-11-voter-registration-by-county.pdf"
    rows: list[dict[str, Any]] = []
    with pdfplumber.open(path) as pdf:
        for pg in pdf.pages:
            for ln in (pg.extract_text() or "").splitlines():
                m = _REG_ROW.match(ln.strip())
                if not m:
                    continue
                county = m.group(1).upper()
                nums = [
                    int(x.replace(",", "")) for x in re.findall(r"[\d,]+", m.group(2))
                ]
                una, dem, rep = nums[0], nums[1], nums[2]
                tot = nums[-1]
                if sum(nums[:-1]) != tot:
                    raise ValueError(
                        f"{path.name} {county}: sum {sum(nums[:-1])} != {tot}"
                    )
                rows.append(
                    {
                        "county": county,
                        "una": una,
                        "dem": dem,
                        "rep": rep,
                        "other": tot - una - dem - rep,
                        "total": tot,
                    }
                )
    df = pd.DataFrame(rows).set_index("county")
    if set(df.index) != set(COUNTY_FIPS):
        raise ValueError(f"{path.name}: expected 21 counties, got {len(df)}")
    return df.loc[list(COUNTY_FIPS)]


def parse_turnout_pdf(year: int) -> pd.DataFrame:
    """Parse an NJ DOS Official General Election Voter Turnout PDF."""
    path = TURNOUT_DIR / f"{year}-official-general-voter-turnout.pdf"
    rows: list[dict[str, Any]] = []
    with pdfplumber.open(path) as pdf:
        for pg in pdf.pages:
            for ln in (pg.extract_text() or "").splitlines():
                m = _TURN_ROW.match(ln.strip())
                if not m:
                    continue
                rows.append(
                    {
                        "county": m.group(1).upper(),
                        "reg": int(m.group(2).replace(",", "")),
                        "cast": int(m.group(3).replace(",", "")),
                        "rejected": int(m.group(4).replace(",", "")),
                    }
                )
    df = pd.DataFrame(rows).set_index("county")
    if set(df.index) != set(COUNTY_FIPS):
        raise ValueError(f"{path.name}: expected 21 counties, got {len(df)}")
    return df.loc[list(COUNTY_FIPS)]


def _normalize_vt_name(raw: str) -> str:
    low = raw.lower()
    if "early" in low:
        return "early"
    if "election day" in low or "eday" in low:
        return "eday"
    if "mail" in low or "vbm" in low:
        return "vbm"
    if "provisional" in low:
        return "prov"
    return "other"


def parse_clarity_detailxml_senate(path: Path) -> dict[str, dict[str, int]]:
    """Extract Senate DEM/REP/Total votes per canonical vote method from Clarity detailxml.zip."""
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read(zf.namelist()[0]))

    for contest in root.findall(".//Contest"):
        txt = (contest.attrib.get("text") or "").upper()
        if "SENAT" not in txt or not ("UNITED" in txt or "U.S." in txt or "US " in txt):
            continue
        out: dict[str, dict[str, int]] = {
            k: {"dem": 0, "rep": 0, "total": 0}
            for k in ("early", "eday", "vbm", "prov", "other")
        }
        for ch in contest.findall("Choice"):
            ct = (ch.attrib.get("text") or "").strip()
            party = (ch.attrib.get("party") or "").upper()
            # Keep only official ballot candidates and aggregate write-in rows
            # (prevents double-counting individual write-in rows in Burlington).
            is_ballot = bool(BALLOT_CANDIDATE.search(ct))
            is_agg_wi = bool(AGGREGATE_WRITE_IN.search(ct))
            if not (is_ballot or is_agg_wi):
                continue
            role = (
                "dem"
                if (is_ballot and (party == "DEM" or "BOOKER" in ct.upper()))
                else (
                    "rep"
                    if (is_ballot and (party == "REP" or "MURPHY" in ct.upper()))
                    else "oth"
                )
            )
            for vt in ch.findall("VoteType"):
                bucket = _normalize_vt_name(vt.attrib.get("name", ""))
                votes = int(vt.attrib.get("votes", "0"))
                if role in ("dem", "rep"):
                    out[bucket][role] += votes
                out[bucket]["total"] += votes
        return out
    raise ValueError(f"{path.name}: U.S. Senate contest not found")


def _parse_camden_pdf_senate_methods() -> dict[str, dict[str, int]]:
    """Parse Camden County PDF page 2 Senate table (TOTAL, Early, VBM, EDay, Prov)."""
    path = PDF_DIR / "camden.pdf"
    with pdfplumber.open(path) as pdf:
        txt = pdf.pages[1].extract_text() or ""
    out = {
        k: {"dem": 0, "rep": 0, "total": 0}
        for k in ("early", "eday", "vbm", "prov", "other")
    }
    in_sen = False
    for ln in txt.splitlines():
        s = ln.strip()
        if s == "United States Senator":
            in_sen = True
            continue
        if not in_sen:
            continue
        if s.startswith("Overvotes"):
            break
        m = re.match(
            r"^(Cory Booker|Justin Murphy|Total Votes Cast).*?\s+"
            r"([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)$",
            s,
        )
        if not m:
            continue
        label = m.group(1)
        tot, early, vbm, eday, prov = (
            int(m.group(i).replace(",", "")) for i in range(2, 7)
        )
        if early + vbm + eday + prov != tot:
            raise ValueError(f"Camden {label}: method sum != {tot}")
        field = (
            "dem"
            if label == "Cory Booker"
            else ("rep" if label == "Justin Murphy" else "total")
        )
        out["early"][field] = early
        out["vbm"][field] = vbm
        out["eday"][field] = eday
        out["prov"][field] = prov
    return out


def _parse_hunterdon_pdf_senate_methods() -> dict[str, dict[str, int]]:
    """Parse Hunterdon County PDF page 1 Senate table (TOTAL, EDay, Early, Mail, Prov)."""
    path = PDF_DIR / "hunterdon.pdf"
    with pdfplumber.open(path) as pdf:
        txt = pdf.pages[0].extract_text() or ""
    out = {
        k: {"dem": 0, "rep": 0, "total": 0}
        for k in ("early", "eday", "vbm", "prov", "other")
    }
    in_sen = False
    for ln in txt.splitlines():
        s = ln.strip()
        if s == "UNITED STATES SENATE":
            in_sen = True
            continue
        if not in_sen:
            continue
        if s.startswith(("Not Assigned", "UNITED STATES HOUSE")):
            break
        m = re.match(
            r"^(REP JUSTIN MURPHY|DEM CORY BOOKER|ETC VERONICA FERNANDEZ|"
            r"SWP JOANNE KUNIANSKY|Write-In Totals)\s+"
            r"([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)$",
            s,
        )
        if not m:
            continue
        label = m.group(1)
        tot, eday, early, vbm, prov = (
            int(m.group(i).replace(",", "")) for i in range(2, 7)
        )
        if eday + early + vbm + prov != tot:
            raise ValueError(f"Hunterdon {label}: method sum != {tot}")
        if "BOOKER" in label:
            out["eday"]["dem"] += eday
            out["early"]["dem"] += early
            out["vbm"]["dem"] += vbm
            out["prov"]["dem"] += prov
        elif "MURPHY" in label:
            out["eday"]["rep"] += eday
            out["early"]["rep"] += early
            out["vbm"]["rep"] += vbm
            out["prov"]["rep"] += prov
        out["eday"]["total"] += eday
        out["early"]["total"] += early
        out["vbm"]["total"] += vbm
        out["prov"]["total"] += prov
    return out


def _parse_salem_pdf_senate_methods() -> dict[str, dict[str, int]]:
    """Parse Salem County PDF page 1 Senate table (Early, EDay, Mail, Prov, Emerg, Fed, Total)."""
    path = PDF_DIR / "salem.pdf"
    with pdfplumber.open(path) as pdf:
        txt = pdf.pages[0].extract_text() or ""
    out = {
        k: {"dem": 0, "rep": 0, "total": 0}
        for k in ("early", "eday", "vbm", "prov", "other")
    }
    in_sen = False
    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("United States Senate"):
            in_sen = True
            continue
        if not in_sen:
            continue
        if s.startswith("United States House"):
            break
        m = re.match(
            r"^(JUSTIN MURPHY REP|CORY BOOKER DEM|Total Votes)\s+"
            r"([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)",
            s,
        )
        if not m:
            continue
        label = m.group(1)
        early, eday, vbm, prov, emerg, fed, tot = (
            int(m.group(i).replace(",", "")) for i in range(2, 9)
        )
        if early + eday + vbm + prov + emerg + fed != tot:
            raise ValueError(f"Salem {label}: method sum != {tot}")
        field = (
            "dem" if "BOOKER" in label else ("rep" if "MURPHY" in label else "total")
        )
        out["early"][field] = early
        out["eday"][field] = eday
        out["vbm"][field] = vbm
        out["prov"][field] = prov
        out["other"][field] = emerg + fed
    return out


def parse_10county_method_margins(margins_df: pd.DataFrame) -> pd.DataFrame:
    """Build 10-county candidate-by-vote-method Senate margins table."""
    sources: dict[str, tuple[str, dict[str, dict[str, int]]]] = {}
    clarity_map = {
        "ATLANTIC": "atlantic",
        "BURLINGTON": "burlington",
        "CAPE MAY": "capemay",
        "ESSEX": "essex",
        "HUDSON": "hudson",
        "MERCER": "mercer",
        "OCEAN": "ocean",
    }
    for county, stem in clarity_map.items():
        zips = sorted(CLARITY_DIR.glob(f"{stem}_*_detailxml.zip"))
        if not zips:
            raise FileNotFoundError(f"missing detailxml.zip for {county}")
        sources[county] = (zips[-1].name, parse_clarity_detailxml_senate(zips[-1]))

    sources["CAMDEN"] = ("camden.pdf", _parse_camden_pdf_senate_methods())
    sources["HUNTERDON"] = ("hunterdon.pdf", _parse_hunterdon_pdf_senate_methods())
    sources["SALEM"] = ("salem.pdf", _parse_salem_pdf_senate_methods())

    rows: list[dict[str, Any]] = []
    for county in sorted(sources):
        src_name, vts = sources[county]
        arch_key, arch_label, arch_color = ARCHETYPE_BY_COUNTY[county]
        sum_dem = sum(v["dem"] for v in vts.values())
        sum_rep = sum(v["rep"] for v in vts.values())
        sum_tot = sum(v["total"] for v in vts.values())
        exp_dem = _as_int(margins_df.loc[county, "sen26_dem"])
        exp_rep = _as_int(margins_df.loc[county, "sen26_rep"])
        d_diff = sum_dem - exp_dem
        r_diff = sum_rep - exp_rep
        if abs(d_diff) > 10 or abs(r_diff) > 10:
            raise ValueError(
                f"{county} method sum ({sum_dem}D/{sum_rep}R) != official ({exp_dem}D/{exp_rep}R)"
            )
        if d_diff != 0 or r_diff != 0:
            logger.info(
                "%s method snapshot vs certified NJ DOS: dDem=%+d, dRep=%+d (%s)",
                county,
                d_diff,
                r_diff,
                src_name,
            )

        eday_m = _margin(vts["eday"]["dem"], vts["eday"]["rep"], vts["eday"]["total"])
        early_m = _margin(
            vts["early"]["dem"], vts["early"]["rep"], vts["early"]["total"]
        )
        vbm_m = _margin(vts["vbm"]["dem"], vts["vbm"]["rep"], vts["vbm"]["total"])
        prov_m = (
            _margin(vts["prov"]["dem"], vts["prov"]["rep"], vts["prov"]["total"])
            if vts["prov"]["total"] > 0
            else np.nan
        )
        all_m = _margin(sum_dem, sum_rep, sum_tot)

        rows.append(
            {
                "county": county,
                "fips": COUNTY_FIPS[county],
                "archetype_key": arch_key,
                "archetype_label": arch_label,
                "archetype_color": arch_color,
                "source": src_name,
                "total_votes": sum_tot,
                "overall_margin": all_m,
                "eday_dem": vts["eday"]["dem"],
                "eday_rep": vts["eday"]["rep"],
                "eday_total": vts["eday"]["total"],
                "eday_share_pct": vts["eday"]["total"] / sum_tot * 100.0,
                "eday_margin": eday_m,
                "early_dem": vts["early"]["dem"],
                "early_rep": vts["early"]["rep"],
                "early_total": vts["early"]["total"],
                "early_share_pct": vts["early"]["total"] / sum_tot * 100.0,
                "early_margin": early_m,
                "vbm_dem": vts["vbm"]["dem"],
                "vbm_rep": vts["vbm"]["rep"],
                "vbm_total": vts["vbm"]["total"],
                "vbm_share_pct": vts["vbm"]["total"] / sum_tot * 100.0,
                "vbm_margin": vbm_m,
                "prov_dem": vts["prov"]["dem"],
                "prov_rep": vts["prov"]["rep"],
                "prov_total": vts["prov"]["total"],
                "prov_margin": prov_m,
                "vbm_minus_eday": vbm_m - eday_m,
                "early_minus_eday": early_m - eday_m,
            }
        )
    return pd.DataFrame(rows).sort_values("fips").reset_index(drop=True)


def parse_periodic_21_counties(
    margins_df: pd.DataFrame,
    hudson_xml_vts: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Parse all 21 official 2026 NJ Periodic Report PDFs for ballot-method shares."""
    rows: list[dict[str, Any]] = []
    for county, fips in COUNTY_FIPS.items():
        fname = PERIODIC_FILES[county]
        path = PERIODIC_DIR / fname
        arch_key, arch_label, arch_color = ARCHETYPE_BY_COUNTY[county]

        if county == "HUDSON":
            # Hudson's periodic PDF reported cumulative ballots (156,796) under EDay and
            # had vbm_issued (13,019) < vbm_recv (19,895); use Hudson's Clarity detailxml.zip.
            early = hudson_xml_vts["early"]["total"]
            eday = hudson_xml_vts["eday"]["total"]
            vbm_tallied = (
                hudson_xml_vts["vbm"]["total"] + hudson_xml_vts["other"]["total"]
            )
            prov_counted = hudson_xml_vts["prov"]["total"]
            vbm_issued: int | None = None
            vbm_recv: int | None = None
            source_note = (
                "hudson_127495_v387352_detailxml.zip (periodic PDF EDay was cumulative)"
            )
        else:
            with pdfplumber.open(path) as pdf:
                p1 = pdf.pages[0].extract_text() or ""
                p_last = pdf.pages[-1].extract_text() or ""

            # Page 1 has the final County summary row for multi-page Morris/Cape May/Monmouth/Salem/Warren.
            use_p1 = county in ("MORRIS", "CAPE MAY", "MONMOUTH", "SALEM", "WARREN")
            txt = p1 if use_p1 else p_last
            line: str | None = None
            # Prefer Municipality TOTALS on Bergen/Atlantic/Essex/Union/Camden/Hunterdon where columns are complete
            patterns = (
                (rf"^{re.escape(county.title())}\s+County\b", r"^Municipality TOTALS\b")
                if use_p1
                else (
                    r"^Municipality TOTALS\b",
                    rf"^{re.escape(county.title())}\s+County\b",
                    r"^Congressional TOTALS\b",
                )
            )
            for pat in patterns:
                for ln in txt.splitlines():
                    if re.search(pat, ln.strip(), re.IGNORECASE) and re.search(
                        r"\d{3,}", ln
                    ):
                        line = ln.strip()
                        break
                if line:
                    break
            if line is None:
                raise ValueError(f"{fname}: county summary line not found")

            # Strip footnote text starting at '*' (e.g., Bergen '*THESE 3 SHOULD MATCH')
            # but keep numbers before '*' (e.g., Sussex '11227*')
            line_clean = re.sub(r"\*[A-Za-z].*$", "", line)
            line_clean = re.sub(r"(\d,\d{3})(\d{2},\d{3})", r"\1 \2", line_clean)
            nums = [
                int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", line_clean)
            ]

            # Right-aligned columns: [..., eday_votes, vbm_issued, vbm_recv, vbm_tallied, vbm_to_proc, prov_recv, prov_counted]
            # Wait: check whether prov_counted is last; Salem Municipality TOTALS omits prov_counted (we used page 1 County row which has all 12!)
            prov_counted = nums[-1]
            vbm_tallied = nums[-4]
            vbm_recv = nums[-5]
            vbm_issued = nums[-6]
            eday = nums[-7]
            # Early Voting Votes Cast sits 2 or 3 columns before eday_votes (before eday_machines_deployed and optional eday_not_included)
            # In all 20 counties, early_votes is the largest number in nums[:-7] (machines deployed is < 1000)
            pre = nums[:-7]
            early_candidates = [x for x in pre if x >= 1000]
            if len(early_candidates) != 1:
                raise ValueError(f"{fname}: ambiguous early voting votes in {pre}")
            early = early_candidates[0]
            source_note = fname

        method_total = early + eday + vbm_tallied + prov_counted
        sen_tot = _as_int(margins_df.loc[county, "sen26_total"])
        ratio = method_total / sen_tot
        if not 0.98 <= ratio <= 1.06:
            raise ValueError(
                f"{county}: periodic method total {method_total:,} vs sen26 {sen_tot:,} (ratio={ratio:.3f})"
            )

        vbm_return_pct = (
            vbm_recv / vbm_issued * 100.0
            if (vbm_issued is not None and vbm_recv is not None and vbm_issued > 0)
            else np.nan
        )

        rows.append(
            {
                "county": county,
                "fips": fips,
                "archetype_key": arch_key,
                "archetype_label": arch_label,
                "archetype_color": arch_color,
                "early_ballots": early,
                "eday_ballots": eday,
                "vbm_ballots": vbm_tallied,
                "prov_ballots": prov_counted,
                "method_total": method_total,
                "early_share_pct": early / method_total * 100.0,
                "eday_share_pct": eday / method_total * 100.0,
                "vbm_share_pct": vbm_tallied / method_total * 100.0,
                "prov_share_pct": prov_counted / method_total * 100.0,
                "vbm_issued": vbm_issued if vbm_issued is not None else pd.NA,
                "vbm_received": vbm_recv if vbm_recv is not None else pd.NA,
                "vbm_return_rate_pct": vbm_return_pct,
                "source": source_note,
            }
        )

    df = pd.DataFrame(rows).sort_values("fips").reset_index(drop=True)
    df["vbm_issued"] = df["vbm_issued"].astype("Int64")
    df["vbm_received"] = df["vbm_received"].astype("Int64")
    return df


def build_all() -> dict[str, Any]:
    """Run the full Story 04 pipeline and write all CSVs and web JSON."""
    cm = pd.read_csv(COUNTY_MARGINS_CSV).set_index("county").loc[list(COUNTY_FIPS)]
    svh = pd.read_csv(SEN_VS_HOUSE_CSV).set_index("county").loc[list(COUNTY_FIPS)]

    reg21 = parse_registration_pdf(2021)
    reg24 = parse_registration_pdf(2024)
    reg25 = parse_registration_pdf(2025)
    reg26 = parse_registration_pdf(2026)

    t20 = parse_turnout_pdf(2020)
    t21 = parse_turnout_pdf(2021)
    t24 = parse_turnout_pdf(2024)
    t25 = parse_turnout_pdf(2025)
    t26_pdf = TURNOUT_DIR / "2026-official-general-voter-turnout.pdf"
    t26 = parse_turnout_pdf(2026) if t26_pdf.exists() else None

    # 10-county candidate-by-method Senate margins
    method_margins_df = parse_10county_method_margins(cm)
    hudson_zip = max(CLARITY_DIR.glob("hudson_*_detailxml.zip"))
    hudson_vts = parse_clarity_detailxml_senate(hudson_zip)

    # All 21 counties vote-method ballot counts
    methods_df = parse_periodic_21_counties(cm, hudson_vts)
    methods_by_c = methods_df.set_index("county")

    # Official 2026 ballots cast & registered voters per county: prefer certified
    # NJ DOS 2026 Voter Turnout PDF (matching 2020-2025 methodology), else Clarity/periodic.
    ballots26_by_c: dict[str, int] = {}
    reg26_turnout_by_c: dict[str, int] = {}
    if t26 is not None:
        for county in COUNTY_FIPS:
            ballots26_by_c[county] = _as_int(t26.loc[county, "cast"])
            reg26_turnout_by_c[county] = _as_int(t26.loc[county, "reg"])
    else:
        for p in sorted(CLARITY_DIR.glob("*_sum.json")):
            stem = p.name.split("_")[0].upper()
            county = "CAPE MAY" if stem == "CAPEMAY" else stem
            data = json.loads(p.read_text(encoding="utf-8"))
            for c in data.get("Contests", []):
                if "SENAT" in str(c.get("C", "")).upper():
                    bc = int(c.get("BC") or 0)
                    if bc > 0:
                        ballots26_by_c[county] = bc
                    break
        for county in COUNTY_FIPS:
            if county not in ballots26_by_c:
                ballots26_by_c[county] = _as_int(
                    methods_by_c.loc[county, "method_total"]
                )
            reg26_turnout_by_c[county] = _as_int(reg26.loc[county, "total"])

    # Build Turnout & Retention 21-county table
    turnout_rows: list[dict[str, Any]] = []
    reg_rows: list[dict[str, Any]] = []
    for county, fips in COUNTY_FIPS.items():
        arch_key, arch_label, arch_color = ARCHETYPE_BY_COUNTY[county]
        d21, r21, tot21 = (
            _as_int(cm.loc[county, "gov21_dem"]),
            _as_int(cm.loc[county, "gov21_rep"]),
            _as_int(cm.loc[county, "gov21_total"]),
        )
        d24, r24, tot24 = (
            _as_int(cm.loc[county, "pres24_dem"]),
            _as_int(cm.loc[county, "pres24_rep"]),
            _as_int(cm.loc[county, "pres24_total"]),
        )
        d25, r25, tot25 = (
            _as_int(cm.loc[county, "gov25_dem"]),
            _as_int(cm.loc[county, "gov25_rep"]),
            _as_int(cm.loc[county, "gov25_total"]),
        )
        d26, r26, tot26 = (
            _as_int(cm.loc[county, "sen26_dem"]),
            _as_int(cm.loc[county, "sen26_rep"]),
            _as_int(cm.loc[county, "sen26_total"]),
        )

        m21 = _margin(d21, r21, tot21)
        m24 = _margin(d24, r24, tot24)
        m25 = _margin(d25, r25, tot25)
        m26 = _margin(d26, r26, tot26)

        bc20, reg20_n = (
            _as_int(t20.loc[county, "cast"]),
            _as_int(t20.loc[county, "reg"]),
        )
        bc21, reg21_n = (
            _as_int(t21.loc[county, "cast"]),
            _as_int(t21.loc[county, "reg"]),
        )
        bc24, reg24_n = (
            _as_int(t24.loc[county, "cast"]),
            _as_int(t24.loc[county, "reg"]),
        )
        bc25, reg25_n = (
            _as_int(t25.loc[county, "cast"]),
            _as_int(t25.loc[county, "reg"]),
        )
        bc26 = ballots26_by_c[county]
        reg26_turnout_n = reg26_turnout_by_c[county]
        reg26_n = _as_int(reg26.loc[county, "total"])

        turnout_rows.append(
            {
                "county": county,
                "fips": fips,
                "archetype_key": arch_key,
                "archetype_label": arch_label,
                "archetype_color": arch_color,
                "turnout20_pct": bc20 / reg20_n * 100.0,
                "turnout21_pct": bc21 / reg21_n * 100.0,
                "turnout24_pct": bc24 / reg24_n * 100.0,
                "turnout25_pct": bc25 / reg25_n * 100.0,
                "turnout26_pct": bc26 / reg26_turnout_n * 100.0,
                "ballots20": bc20,
                "ballots21": bc21,
                "ballots24": bc24,
                "ballots25": bc25,
                "ballots26": bc26,
                "reg26_official": reg26_turnout_n,
                "reg26_svrs": reg26_n,
                "ret_d_25_to_26_pct": d26 / d25 * 100.0,
                "ret_r_25_to_26_pct": r26 / r25 * 100.0,
                "ret_tot_25_to_26_pct": tot26 / tot25 * 100.0,
                "ret_d_24_to_26_pct": d26 / d24 * 100.0,
                "ret_r_24_to_26_pct": r26 / r24 * 100.0,
                "ret_d_24_to_25_pct": d25 / d24 * 100.0,
                "ret_r_24_to_25_pct": r25 / r24 * 100.0,
                "delta_d_25_to_26": d26 - d25,
                "delta_r_25_to_26": r26 - r25,
                "delta_tot_25_to_26": tot26 - tot25,
                "delta_d_24_to_26": d26 - d24,
                "delta_r_24_to_26": r26 - r24,
                "gov25_margin": m25,
                "sen26_margin": m26,
                "house26_margin": _as_float(svh.loc[county, "house26_margin"]),
                "swing_gov25_to_sen26": m26 - m25,
                "swing_pres24_to_gov25": m25 - m24,
                "swing_pres24_to_sen26": m26 - m24,
                "booker_beat_sherrill_raw": d26 > d25,
            }
        )

        # Registration row
        rm21 = _margin(
            _as_int(reg21.loc[county, "dem"]),
            _as_int(reg21.loc[county, "rep"]),
            _as_int(reg21.loc[county, "total"]),
        )
        rm24 = _margin(
            _as_int(reg24.loc[county, "dem"]),
            _as_int(reg24.loc[county, "rep"]),
            _as_int(reg24.loc[county, "total"]),
        )
        rm25 = _margin(
            _as_int(reg25.loc[county, "dem"]),
            _as_int(reg25.loc[county, "rep"]),
            _as_int(reg25.loc[county, "total"]),
        )
        rm26 = _margin(
            _as_int(reg26.loc[county, "dem"]),
            _as_int(reg26.loc[county, "rep"]),
            reg26_n,
        )
        reg_rows.append(
            {
                "county": county,
                "fips": fips,
                "archetype_key": arch_key,
                "archetype_label": arch_label,
                "archetype_color": arch_color,
                "reg21_total": _as_int(reg21.loc[county, "total"]),
                "reg21_dem": _as_int(reg21.loc[county, "dem"]),
                "reg21_rep": _as_int(reg21.loc[county, "rep"]),
                "reg21_una": _as_int(reg21.loc[county, "una"]),
                "reg21_margin": rm21,
                "reg24_total": _as_int(reg24.loc[county, "total"]),
                "reg24_dem": _as_int(reg24.loc[county, "dem"]),
                "reg24_rep": _as_int(reg24.loc[county, "rep"]),
                "reg24_una": _as_int(reg24.loc[county, "una"]),
                "reg24_margin": rm24,
                "reg25_total": _as_int(reg25.loc[county, "total"]),
                "reg25_dem": _as_int(reg25.loc[county, "dem"]),
                "reg25_rep": _as_int(reg25.loc[county, "rep"]),
                "reg25_una": _as_int(reg25.loc[county, "una"]),
                "reg25_margin": rm25,
                "reg26_total": reg26_n,
                "reg26_dem": _as_int(reg26.loc[county, "dem"]),
                "reg26_rep": _as_int(reg26.loc[county, "rep"]),
                "reg26_una": _as_int(reg26.loc[county, "una"]),
                "reg26_dem_pct": _as_int(reg26.loc[county, "dem"]) / reg26_n * 100.0,
                "reg26_rep_pct": _as_int(reg26.loc[county, "rep"]) / reg26_n * 100.0,
                "reg26_una_pct": _as_int(reg26.loc[county, "una"]) / reg26_n * 100.0,
                "reg26_margin": rm26,
                "reg_shift_21_to_26": rm26 - rm21,
                "reg_shift_24_to_26": rm26 - rm24,
                "gov21_margin": m21,
                "pres24_margin": m24,
                "gov25_margin": m25,
                "sen26_margin": m26,
                "vote_shift_21_to_26": m26 - m21,
                "vote_minus_reg_21": m21 - rm21,
                "vote_minus_reg_24": m24 - rm24,
                "vote_minus_reg_25": m25 - rm25,
                "vote_minus_reg_26": m26 - rm26,
            }
        )

    turnout_df = pd.DataFrame(turnout_rows).sort_values("fips").reset_index(drop=True)
    reg_df = pd.DataFrame(reg_rows).sort_values("fips").reset_index(drop=True)

    # Statewide aggregates
    sw_d25, sw_r25, sw_t25 = (
        int(cm["gov25_dem"].sum()),
        int(cm["gov25_rep"].sum()),
        int(cm["gov25_total"].sum()),
    )
    sw_d24, sw_r24, sw_t24 = (
        int(cm["pres24_dem"].sum()),
        int(cm["pres24_rep"].sum()),
        int(cm["pres24_total"].sum()),
    )
    sw_d26, sw_r26, sw_t26 = (
        int(cm["sen26_dem"].sum()),
        int(cm["sen26_rep"].sum()),
        int(cm["sen26_total"].sum()),
    )
    sw_d21, sw_r21, sw_t21 = (
        int(cm["gov21_dem"].sum()),
        int(cm["gov21_rep"].sum()),
        int(cm["gov21_total"].sum()),
    )

    sw_m21 = _margin(sw_d21, sw_r21, sw_t21)
    sw_m24 = _margin(sw_d24, sw_r24, sw_t24)
    sw_m25 = _margin(sw_d25, sw_r25, sw_t25)
    sw_m26 = _margin(sw_d26, sw_r26, sw_t26)

    def _sw_reg(
        df_r: pd.DataFrame, vote_m: float, year: int, label: str
    ) -> dict[str, Any]:
        tot = int(df_r["total"].sum())
        d = int(df_r["dem"].sum())
        r = int(df_r["rep"].sum())
        u = int(df_r["una"].sum())
        rm = _margin(d, r, tot)
        return {
            "year": year,
            "label": label,
            "total": tot,
            "dem": d,
            "rep": r,
            "una": u,
            "dem_pct": _r(d / tot * 100.0),
            "rep_pct": _r(r / tot * 100.0),
            "una_pct": _r(u / tot * 100.0),
            "reg_margin": _r(rm),
            "vote_margin": _r(vote_m),
            "vote_minus_reg": _r(vote_m - rm),
        }

    reg_timeline = [
        _sw_reg(reg21, sw_m21, 2021, "2021 Gov"),
        _sw_reg(reg24, sw_m24, 2024, "2024 Pres"),
        _sw_reg(reg25, sw_m25, 2025, "2025 Gov"),
        _sw_reg(reg26, sw_m26, 2026, "2026 Sen"),
    ]

    turnout_timeline = [
        {
            "year": 2020,
            "label": "2020 Pres",
            "reg": int(t20["reg"].sum()),
            "cast": int(t20["cast"].sum()),
            "turnout_pct": _r(int(t20["cast"].sum()) / int(t20["reg"].sum()) * 100.0),
        },
        {
            "year": 2021,
            "label": "2021 Gov",
            "reg": int(t21["reg"].sum()),
            "cast": int(t21["cast"].sum()),
            "turnout_pct": _r(int(t21["cast"].sum()) / int(t21["reg"].sum()) * 100.0),
        },
        {
            "year": 2024,
            "label": "2024 Pres",
            "reg": int(t24["reg"].sum()),
            "cast": int(t24["cast"].sum()),
            "turnout_pct": _r(int(t24["cast"].sum()) / int(t24["reg"].sum()) * 100.0),
        },
        {
            "year": 2025,
            "label": "2025 Gov",
            "reg": int(t25["reg"].sum()),
            "cast": int(t25["cast"].sum()),
            "turnout_pct": _r(int(t25["cast"].sum()) / int(t25["reg"].sum()) * 100.0),
        },
        {
            "year": 2026,
            "label": "2026 Sen",
            "reg": int(turnout_df["reg26_official"].sum()),
            "cast": int(turnout_df["ballots26"].sum()),
            "turnout_pct": _r(
                int(turnout_df["ballots26"].sum())
                / int(turnout_df["reg26_official"].sum())
                * 100.0
            ),
        },
    ]

    sw_early = int(methods_df["early_ballots"].sum())
    sw_eday = int(methods_df["eday_ballots"].sum())
    sw_vbm = int(methods_df["vbm_ballots"].sum())
    sw_prov = int(methods_df["prov_ballots"].sum())
    sw_mtot = int(methods_df["method_total"].sum())

    # Combined 10-county candidate-by-method Senate margins
    m10_eday = _margin(
        int(method_margins_df["eday_dem"].sum()),
        int(method_margins_df["eday_rep"].sum()),
        int(method_margins_df["eday_total"].sum()),
    )
    m10_early = _margin(
        int(method_margins_df["early_dem"].sum()),
        int(method_margins_df["early_rep"].sum()),
        int(method_margins_df["early_total"].sum()),
    )
    m10_vbm = _margin(
        int(method_margins_df["vbm_dem"].sum()),
        int(method_margins_df["vbm_rep"].sum()),
        int(method_margins_df["vbm_total"].sum()),
    )
    m10_prov = _margin(
        int(method_margins_df["prov_dem"].sum()),
        int(method_margins_df["prov_rep"].sum()),
        int(method_margins_df["prov_total"].sum()),
    )

    # Assemble per-county unified records for web bundle
    reg_by_c = reg_df.set_index("county")
    turn_by_c = turnout_df.set_index("county")
    counties_payload: list[dict[str, Any]] = []
    for county, fips in COUNTY_FIPS.items():
        tr = turn_by_c.loc[county]
        rg = reg_by_c.loc[county]
        mt = methods_by_c.loc[county]
        counties_payload.append(
            {
                "county": county.title(),
                "fips": fips,
                "arch_key": str(tr["archetype_key"]),
                "arch_label": str(tr["archetype_label"]),
                "arch_color": str(tr["archetype_color"]),
                "t20": _r(tr["turnout20_pct"], 1),
                "t21": _r(tr["turnout21_pct"], 1),
                "t24": _r(tr["turnout24_pct"], 1),
                "t25": _r(tr["turnout25_pct"], 1),
                "t26": _r(tr["turnout26_pct"], 1),
                "bc25": _as_int(tr["ballots25"]),
                "bc26": _as_int(tr["ballots26"]),
                "ret_d25": _r(tr["ret_d_25_to_26_pct"], 1),
                "ret_r25": _r(tr["ret_r_25_to_26_pct"], 1),
                "ret_t25": _r(tr["ret_tot_25_to_26_pct"], 1),
                "ret_d24": _r(tr["ret_d_24_to_26_pct"], 1),
                "ret_r24": _r(tr["ret_r_24_to_26_pct"], 1),
                "dD25": _as_int(tr["delta_d_25_to_26"]),
                "dR25": _as_int(tr["delta_r_25_to_26"]),
                "dT25": _as_int(tr["delta_tot_25_to_26"]),
                "beat_sherrill": bool(tr["booker_beat_sherrill_raw"]),
                "gov25": _r(tr["gov25_margin"]),
                "sen26": _r(tr["sen26_margin"]),
                "sw25_26": _r(tr["swing_gov25_to_sen26"]),
                "sw24_26": _r(tr["swing_pres24_to_sen26"]),
                "early_pct": _r(mt["early_share_pct"], 1),
                "eday_pct": _r(mt["eday_share_pct"], 1),
                "vbm_pct": _r(mt["vbm_share_pct"], 1),
                "prov_pct": _r(mt["prov_share_pct"], 1),
                "early_n": _as_int(mt["early_ballots"]),
                "eday_n": _as_int(mt["eday_ballots"]),
                "vbm_n": _as_int(mt["vbm_ballots"]),
                "prov_n": _as_int(mt["prov_ballots"]),
                "vbm_ret": _r(mt["vbm_return_rate_pct"], 1),
                "reg21_m": _r(rg["reg21_margin"]),
                "reg24_m": _r(rg["reg24_margin"]),
                "reg25_m": _r(rg["reg25_margin"]),
                "reg26_m": _r(rg["reg26_margin"]),
                "reg26_dem_pct": _r(rg["reg26_dem_pct"], 1),
                "reg26_rep_pct": _r(rg["reg26_rep_pct"], 1),
                "reg26_una_pct": _r(rg["reg26_una_pct"], 1),
                "reg_shift_21_26": _r(rg["reg_shift_21_to_26"]),
                "vote_shift_21_26": _r(rg["vote_shift_21_to_26"]),
                "vote_minus_reg_26": _r(rg["vote_minus_reg_26"]),
                "vote_minus_reg_21": _r(rg["vote_minus_reg_21"]),
            }
        )

    method_margins_payload = [
        {
            "county": str(r["county"]).title(),
            "fips": str(r["fips"]),
            "arch_label": str(r["archetype_label"]),
            "arch_color": str(r["archetype_color"]),
            "total": _as_int(r["total_votes"]),
            "overall": _r(r["overall_margin"]),
            "eday": _r(r["eday_margin"]),
            "early": _r(r["early_margin"]),
            "vbm": _r(r["vbm_margin"]),
            "prov": _r(r["prov_margin"]),
            "eday_pct": _r(r["eday_share_pct"], 1),
            "early_pct": _r(r["early_share_pct"], 1),
            "vbm_pct": _r(r["vbm_share_pct"], 1),
            "vbm_minus_eday": _r(r["vbm_minus_eday"]),
            "early_minus_eday": _r(r["early_minus_eday"]),
            "eday_d": _as_int(r["eday_dem"]),
            "eday_r": _as_int(r["eday_rep"]),
            "early_d": _as_int(r["early_dem"]),
            "early_r": _as_int(r["early_rep"]),
            "vbm_d": _as_int(r["vbm_dem"]),
            "vbm_r": _as_int(r["vbm_rep"]),
        }
        for _, r in method_margins_df.sort_values(
            "vbm_minus_eday", ascending=False
        ).iterrows()
    ]

    ex_ocean = turnout_df[turnout_df["county"] != "OCEAN"]
    payload: dict[str, Any] = {
        "meta": {
            "ret_d_25_to_26_pct": _r(sw_d26 / sw_d25 * 100.0, 1),
            "ret_r_25_to_26_pct": _r(sw_r26 / sw_r25 * 100.0, 1),
            "ret_tot_25_to_26_pct": _r(sw_t26 / sw_t25 * 100.0, 1),
            "ret_d_24_to_26_pct": _r(sw_d26 / sw_d24 * 100.0, 1),
            "ret_r_24_to_26_pct": _r(sw_r26 / sw_r24 * 100.0, 1),
            "delta_d_25_to_26": sw_d26 - sw_d25,
            "delta_r_25_to_26": sw_r26 - sw_r25,
            "delta_tot_25_to_26": sw_t26 - sw_t25,
            "delta_d_24_to_26": sw_d26 - sw_d24,
            "delta_r_24_to_26": sw_r26 - sw_r24,
            "counties_booker_beat_sherrill": int(
                turnout_df["booker_beat_sherrill_raw"].sum()
            ),
            "sw_methods": {
                "early": sw_early,
                "eday": sw_eday,
                "vbm": sw_vbm,
                "prov": sw_prov,
                "total": sw_mtot,
                "early_pct": _r(sw_early / sw_mtot * 100.0, 1),
                "eday_pct": _r(sw_eday / sw_mtot * 100.0, 1),
                "vbm_pct": _r(sw_vbm / sw_mtot * 100.0, 1),
                "prov_pct": _r(sw_prov / sw_mtot * 100.0, 1),
            },
            "method_10_summary": {
                "n_counties": len(method_margins_df),
                "votes": int(method_margins_df["total_votes"].sum()),
                "share_of_state_pct": _r(
                    int(method_margins_df["total_votes"].sum()) / sw_t26 * 100.0, 1
                ),
                "eday_margin": _r(m10_eday),
                "early_margin": _r(m10_early),
                "vbm_margin": _r(m10_vbm),
                "prov_margin": _r(m10_prov),
                "vbm_minus_eday": _r(m10_vbm - m10_eday),
            },
            "reg_21_to_26_rep_net": int(reg26["rep"].sum() - reg21["rep"].sum()),
            "reg_21_to_26_dem_net": int(reg26["dem"].sum() - reg21["dem"].sum()),
            "reg_21_to_26_margin_shift": _r(
                reg_timeline[-1]["reg_margin"] - reg_timeline[0]["reg_margin"]
            ),
            "vote_21_to_26_margin_shift": _r(sw_m26 - sw_m21),
            "correlations": {
                "turnout_ret_vs_swing_25_26": _corr(
                    turnout_df["ret_tot_25_to_26_pct"],
                    turnout_df["swing_gov25_to_sen26"],
                ),
                "turnout_ret_vs_swing_25_26_ex_ocean": _corr(
                    ex_ocean["ret_tot_25_to_26_pct"],
                    ex_ocean["swing_gov25_to_sen26"],
                ),
                "reg_shift_vs_vote_shift_21_26": _corr(
                    reg_df["reg_shift_21_to_26"],
                    reg_df["vote_shift_21_to_26"],
                ),
            },
        },
        "turnout_timeline": turnout_timeline,
        "reg_timeline": reg_timeline,
        "counties": counties_payload,
        "method_margins_10": method_margins_payload,
    }

    PROCESSED.mkdir(parents=True, exist_ok=True)
    DOCS_DATA.mkdir(parents=True, exist_ok=True)

    turnout_df.to_csv(OUT_TURNOUT_CSV, index=False, float_format="%.2f")
    reg_df.to_csv(OUT_REG_CSV, index=False, float_format="%.2f")
    methods_df.to_csv(OUT_METHODS_CSV, index=False, float_format="%.2f")
    method_margins_df.to_csv(OUT_METHOD_MARGINS_CSV, index=False, float_format="%.2f")
    OUT_WEB_JSON.write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )
    logger.info(
        "wrote Story 04 outputs (%d counties, %d candidate-by-method counties, %d total periodic ballots)",
        len(turnout_df),
        len(method_margins_df),
        sw_mtot,
    )
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_all()


if __name__ == "__main__":
    main()
