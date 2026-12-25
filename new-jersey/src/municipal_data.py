"""Build the 564-municipality crosswalk, demographics, tax/utility proxies, and 2020-2026 election panel.

Combines:
- NJGIN Layer 8 municipal boundaries (565 features -> 564 modern municipalities,
  merging Pine Valley Borough 0429 into Pine Hill Borough 0428 per their 2022 merger)
- U.S. Census Bureau ACS 2024 5-Year county-subdivision estimates (10-digit GEOID)
- NJDEP Layer 10 Electric Utilities Territory Map (spatial join to municipal centroids)
- NJ Division of Taxation 2025 Effective Tax Rates & 2025/2026 Average Residential Tax Stats
- Certified NJ Division of Elections municipal PDFs across all 21 counties:
  2020 President, 2020 U.S. Senate, 2024 President, 2025 Governor, 2025 Ballots Cast,
  2026 U.S. Senate, 2026 U.S. House (NJ-01 through NJ-12), and 2026 Ballots Cast.

Outputs:
- ``data/processed/nj_municipal_crosswalk.csv`` (564 municipalities)
- ``data/processed/nj_municipal_2020_2026.csv`` (564 municipalities, full analytical panel)

Run: uv run python -m src.municipal_data
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pdfplumber

from src.counties import COUNTY_FIPS
from src.two_stage_story import ARCHETYPES

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

NJ_MUNIS_GEOJSON = RAW / "geo" / "nj_munis_njgin.geojson"
NJ_ELECTRIC_GEOJSON = RAW / "geo" / "nj_electric_utilities_njdep.geojson"
ACS_2024_JSON = RAW / "acs" / "acs5_2024_nj_cousub.json"
TAX_RATES_2025_PDF = RAW / "tax" / "2025taxrates.pdf"
AVG_RES_2025_PDF = RAW / "tax" / "2025AvgResStat.pdf"
AVG_RES_2026_PDF = RAW / "tax" / "2026AvgResStat.pdf"

OUT_CROSSWALK_CSV = PROCESSED / "nj_municipal_crosswalk.csv"
OUT_PANEL_CSV = PROCESSED / "nj_municipal_2020_2026.csv"

COUNTY_SLUGS: dict[str, str] = {
    "ATLANTIC": "atlantic",
    "BERGEN": "bergen",
    "BURLINGTON": "burlington",
    "CAMDEN": "camden",
    "CAPE MAY": "capemay",
    "CUMBERLAND": "cumberland",
    "ESSEX": "essex",
    "GLOUCESTER": "gloucester",
    "HUDSON": "hudson",
    "HUNTERDON": "hunterdon",
    "MERCER": "mercer",
    "MIDDLESEX": "middlesex",
    "MONMOUTH": "monmouth",
    "MORRIS": "morris",
    "OCEAN": "ocean",
    "PASSAIC": "passaic",
    "SALEM": "salem",
    "SOMERSET": "somerset",
    "SUSSEX": "sussex",
    "UNION": "union",
    "WARREN": "warren",
}

ARCHETYPE_BY_COUNTY: dict[str, tuple[str, str, str]] = {
    c: (a.key, a.label, a.color) for a in ARCHETYPES for c in a.counties
}

# Non-municipal summary/special rows printed at the bottom of NJ DOS municipal PDFs.
NON_MUNI_PATTERNS = (
    re.compile(r"^total\b", re.IGNORECASE),
    re.compile(r"^county\s+total", re.IGNORECASE),
    re.compile(r"totals?$", re.IGNORECASE),
    re.compile(r"overseas", re.IGNORECASE),
    re.compile(r"federal", re.IGNORECASE),
    re.compile(r"removed\s+resident", re.IGNORECASE),
    re.compile(r"presidential\s+ballot", re.IGNORECASE),
    re.compile(r"provisionals?$", re.IGNORECASE),
    re.compile(r"mail[- ]?in", re.IGNORECASE),
    re.compile(r"unassigned", re.IGNORECASE),
    re.compile(r"^hand\s+count", re.IGNORECASE),
    re.compile(r"^early\s+voting", re.IGNORECASE),
    re.compile(r"^emergency", re.IGNORECASE),
    re.compile(r"^military", re.IGNORECASE),
    re.compile(r"^unknown", re.IGNORECASE),
    re.compile(r"^countywide", re.IGNORECASE),
)

# Explicit aliases for NJ DOS / Taxation typos & abbreviations -> exact NJGIN MUN_LABEL.
# Mapping to MUN_LABEL (never hardcoded MUN_CODE integers) guarantees zero code-swap bugs.
EXPLICIT_MUNI_ALIASES: dict[tuple[str, str], str] = {
    # Pine Valley (0429) merged into Pine Hill (0428) on Jan 1, 2022
    ("CAMDEN", "pine valley"): "Pine Hill Borough",
    ("CAMDEN", "pine valley boro"): "Pine Hill Borough",
    ("CAMDEN", "pine valley borough"): "Pine Hill Borough",
    ("CAMDEN", "gloucester townshp"): "Gloucester Township",
    ("CAMDEN", "cherry hill twnshp"): "Cherry Hill Township",
    ("CAMDEN", "travistock boro"): "Tavistock Borough",
    ("CAMDEN", "tavistok boro"): "Tavistock Borough",
    ("CAMDEN", "mt ephraim"): "Mount Ephraim Borough",
    ("BERGEN", "closterboro"): "Closter Borough",
    ("BERGEN", "teter"): "Teterboro Borough",
    ("BERGEN", "s hackensack"): "South Hackensack Township",
    ("BERGEN", "washington"): "Washington Township",
    ("BERGEN", "hasbrouck hghts boro"): "Hasbrouck Heights Borough",
    ("BERGEN", "upper saddle riv boro"): "Upper Saddle River Borough",
    ("BURLINGTON", "cinnnaminson twp"): "Cinnaminson Township",
    ("BURLINGTON", "mt holly"): "Mount Holly Township",
    ("BURLINGTON", "mt laurel"): "Mount Laurel Township",
    ("CUMBERLAND", "millville city **rad"): "Millville City",
    ("CUMBERLAND", "bridgeton city of"): "Bridgeton City",
    ("ESSEX", "caldwell"): "Caldwell Borough",
    ("ESSEX", "caldwell twp"): "Caldwell Borough",
    ("ESSEX", "verona boro"): "Verona Township",
    ("ESSEX", "orange"): "City of Orange Township",
    ("ESSEX", "orange city"): "City of Orange Township",
    ("ESSEX", "city of orange"): "City of Orange Township",
    ("ESSEX", "south orange"): "South Orange Village Township",
    ("ESSEX", "south orange village"): "South Orange Village Township",
    ("ESSEX", "glen ridge"): "Glen Ridge Borough",
    ("MERCER", "princeton boro"): "Princeton",
    ("MERCER", "princeton twp"): "Princeton",
    ("MERCER", "washington twp"): "Robbinsville Township",
    ("MERCER", "trenton, city of"): "Trenton City",
    ("MIDDLESEX", "sayerville boro"): "Sayreville Borough",
    ("MONMOUTH", "neptune"): "Neptune Township",
    ("MONMOUTH", "ocean"): "Ocean Township",
    ("MONMOUTH", "spring lake heights bor"): "Spring Lake Heights Borough",
    ("MORRIS", "mt arlington"): "Mount Arlington Borough",
    ("MORRIS", "mt olive"): "Mount Olive Township",
    ("MORRIS", "parsippany"): "Parsippany-Troy Hills Township",
    ("MORRIS", "parsippany tr hls twp"): "Parsippany-Troy Hills Township",
    ("OCEAN", "pt pleasant beach"): "Point Pleasant Beach Borough",
    ("OCEAN", "pt pleasant"): "Point Pleasant Borough",
    ("OCEAN", "pt pleasant boro"): "Point Pleasant Borough",
    ("OCEAN", "point pleasant"): "Point Pleasant Borough",
    ("OCEAN", "ocean"): "Ocean Township",
    ("PASSAIC", "west paterson"): "Woodland Park Borough",
    ("SALEM", "lower alloway creek twp"): "Lower Alloways Creek Township",
    ("SOMERSET", "peapack gladstone"): "Peapack-Gladstone Borough",
    ("SOMERSET", "peapack and gladstone"): "Peapack-Gladstone Borough",
    ("SOMERSET", "peapack-gladstone"): "Peapack-Gladstone Borough",
    ("ATLANTIC", "estelle manor"): "Estell Manor City",
    ("ATLANTIC", "ventnor"): "Ventnor City",
    ("HUNTERDON", "clinton"): "Clinton Town",
    ("WARREN", "hacketstown town"): "Hackettstown Town",
    ("WARREN", "phillpsburg town"): "Phillipsburg Town",
}


def _point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-18) + xi
        ):
            inside = not inside
        j = i
    return inside


def _point_in_geometry(lon: float, lat: float, geom: dict[str, Any]) -> bool:
    gtype = geom["type"]
    coords = geom["coordinates"]
    if gtype == "Polygon":
        if not _point_in_ring(lon, lat, coords[0]):
            return False
        return not any(_point_in_ring(lon, lat, hole) for hole in coords[1:])
    if gtype == "MultiPolygon":
        for poly in coords:
            if _point_in_ring(lon, lat, poly[0]) and not any(
                _point_in_ring(lon, lat, hole) for hole in poly[1:]
            ):
                return True
    return False


def _ring_area_centroid(ring: list[list[float]]) -> tuple[float, float, float]:
    area = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(len(ring) - 1):
        x0, y0 = ring[i][0], ring[i][1]
        x1, y1 = ring[i + 1][0], ring[i + 1][1]
        cross = x0 * y1 - x1 * y0
        area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    area *= 0.5
    if abs(area) < 1e-12:
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        return 0.0, float(np.mean(xs)), float(np.mean(ys))
    return abs(area), cx / (6.0 * area), cy / (6.0 * area)


def _geometry_representative_point(geom: dict[str, Any]) -> tuple[float, float]:
    """Return a point guaranteed to lie inside the largest polygon of ``geom``."""
    gtype = geom["type"]
    polys = [geom["coordinates"]] if gtype == "Polygon" else geom["coordinates"]
    best_ring = max(polys, key=lambda p: _ring_area_centroid(p[0])[0])[0]
    _, cx, cy = _ring_area_centroid(best_ring)
    if _point_in_ring(cx, cy, best_ring):
        return cx, cy
    # Fallback: sample interior grid inside bbox of largest ring
    xs = [p[0] for p in best_ring]
    ys = [p[1] for p in best_ring]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    for gy in np.linspace(min_y, max_y, 11)[1:-1]:
        for gx in np.linspace(min_x, max_x, 11)[1:-1]:
            if _point_in_ring(float(gx), float(gy), best_ring):
                return float(gx), float(gy)
    return cx, cy


def _canon_utility(label: str, name: str) -> str:
    low_l = label.strip().upper()
    low_n = name.strip().lower()
    if low_l == "PSE&G":
        return "PSE&G"
    if low_l == "JCP&L":
        return "JCP&L"
    if low_l == "ACE":
        return "ACE"
    if "rockland" in low_l.lower() or "rockland" in low_n:
        return "RECO"
    if "cooperative" in low_l.lower() or "sussex rural" in low_n:
        return "Sussex Rural Co-op"
    if "municipal" in low_l.lower() or "municipal" in low_n:
        return "Municipal"
    return label.strip() or "Other"


def _assign_electric_utilities(
    muni_features: list[dict[str, Any]],
) -> dict[str, str]:
    """Spatially join each municipality's representative interior point to NJDEP electric utilities."""
    elec = json.loads(NJ_ELECTRIC_GEOJSON.read_text(encoding="utf-8"))
    util_polys: list[tuple[str, dict[str, Any], tuple[float, float, float, float]]] = []
    for feat in elec["features"]:
        props = feat["properties"]
        util = _canon_utility(str(props.get("LABEL", "")), str(props.get("NAME", "")))
        geom = feat["geometry"]
        coords = geom["coordinates"]
        pts = (
            [p for ring in coords for p in ring]
            if geom["type"] == "Polygon"
            else [p for poly in coords for ring in poly for p in ring]
        )
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        util_polys.append((util, geom, (min(xs), min(ys), max(xs), max(ys))))

    out: dict[str, str] = {}
    for feat in muni_features:
        code = str(feat["properties"]["MUN_CODE"]).zfill(4)
        lon, lat = _geometry_representative_point(feat["geometry"])
        found: str | None = None
        for util, geom, (x0, y0, x1, y1) in util_polys:
            if (
                x0 <= lon <= x1
                and y0 <= lat <= y1
                and _point_in_geometry(lon, lat, geom)
            ):
                found = util
                break
        if found is None:
            # Nearest utility polygon bbox center fallback (rare shoreline sliver)
            best_d = float("inf")
            for util, _, (x0, y0, x1, y1) in util_polys:
                d = (lon - 0.5 * (x0 + x1)) ** 2 + (lat - 0.5 * (y0 + y1)) ** 2
                if d < best_d:
                    best_d = d
                    found = util
        out[code] = found or "Other"
    return out


def _clean_muni_token(raw: str) -> str:
    # Split concatenated CamelCase suffixes like "MaywoodBoro", "RiversideTwp.", "WinslowTwp."
    s = re.sub(r"([a-z])(Boro|Twp|Township|Borough|City)\b", r"\1 \2", raw.strip())
    s = s.lower()
    s = s.replace("\u2019", "'").replace("`", "'")
    s = re.sub(r"\bst\.\s*", "st ", s)
    s = re.sub(r"\bmt\.\s*", "mt ", s)
    s = re.sub(r"\bpt\.\s*", "pt ", s)
    s = re.sub(r"\btwp\.", "twp", s)
    s = re.sub(r"\bboro\.", "boro", s)
    s = re.sub(r"\bvil\.", "village", s)
    s = s.replace(".", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_muni_type(tok: str) -> tuple[str, str]:
    """Return (base_name, canonical_type_suffix or '')."""
    t = _clean_muni_token(tok)
    # Remove duplicate trailing type words e.g. "atlantic city city", "corbin city city"
    t = re.sub(r"\bcity city$", "city", t)
    t = re.sub(r"\bvillage township$", "village", t)
    t = re.sub(r"\bborough township$", "boro", t)
    t = re.sub(r"\bboro twp$", "boro", t)
    t = re.sub(r"\bcity twp$", "city", t)
    # Handle "trenton, city of", "bridgeton city of", "twp of robbinsville", "city of orange"
    m_trail_of = re.match(r"^(.+?)[,\s]+(?:city|twp|township|boro|borough) of$", t)
    if m_trail_of:
        return m_trail_of.group(1).strip(), ""
    m_city_of = re.match(r"^city of (.+?)(?: twp| township)?$", t)
    if m_city_of:
        return m_city_of.group(1).strip(), "city"
    m_twp_of = re.match(r"^(?:township|twp) of (.+)$", t)
    if m_twp_of:
        return m_twp_of.group(1).strip(), "twp"
    m_boro_of = re.match(r"^(?:borough|boro) of (.+)$", t)
    if m_boro_of:
        return m_boro_of.group(1).strip(), "boro"

    # Match trailing municipal type
    for pat, canon in (
        (r"\s+(?:township|townshp|twnshp|townsip|twp)$", "twp"),
        (r"\s+(?:borough|boro|bor)$", "boro"),
        (r"\s+(?:village)$", "village"),
        (r"\s+(?:town)$", "town"),
        (r"\s+(?:city)$", "city"),
    ):
        if re.search(pat, t):
            base = re.sub(pat, "", t).strip()
            # Keep "city" as part of proper name for Atlantic City, Jersey City, etc.
            if canon == "city" and base in (
                "atlantic",
                "corbin",
                "egg harbor",
                "gloucester",
                "jersey",
                "ocean",
                "sea isle",
                "union",
                "ventnor",
            ):
                return f"{base} city", "city"
            return base, canon
    return t, ""


class MuniResolver:
    """Resolve municipal name strings within each NJ county to 4-digit NJ MUN_CODE."""

    def __init__(self, crosswalk: pd.DataFrame) -> None:
        self._by_exact: dict[tuple[str, str], str] = {}
        self._by_label: dict[tuple[str, str], str] = {}
        self._by_base_type: dict[tuple[str, str, str], str] = {}
        self._by_base: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._by_compact: dict[tuple[str, str], list[str]] = defaultdict(list)

        for _, row in crosswalk.iterrows():
            county = str(row["county"]).upper()
            code = str(row["mun_code"]).zfill(4)
            self._by_label[(county, str(row["mun_label"]))] = code
            for col in ("mun_label", "mun_short", "mun_njgin"):
                val = str(row[col])
                tok = _clean_muni_token(val)
                self._by_exact[(county, tok)] = code
                base, mtype = _strip_muni_type(val)
                if mtype:
                    self._by_base_type[(county, base, mtype)] = code
                if code not in self._by_base[(county, base)]:
                    self._by_base[(county, base)].append(code)
                compact = re.sub(r"[^a-z0-9]", "", base)
                if code not in self._by_compact[(county, compact)]:
                    self._by_compact[(county, compact)].append(code)

        # Resolve and validate all explicit aliases against exact NJGIN MUN_LABELs
        self._aliases: dict[tuple[str, str], str] = {}
        for (county, alias_tok), target_label in EXPLICIT_MUNI_ALIASES.items():
            if (county, target_label) not in self._by_label:
                raise ValueError(
                    f"Invalid alias target ({county}, {target_label!r}) not in NJGIN crosswalk"
                )
            self._aliases[(county, alias_tok)] = self._by_label[(county, target_label)]

    def resolve(self, county: str, raw_name: str) -> str | None:
        c = county.upper()
        tok = _clean_muni_token(raw_name)
        if not tok:
            return None
        if (c, tok) in self._aliases:
            return self._aliases[(c, tok)]
        if (c, tok) in self._by_exact:
            return self._by_exact[(c, tok)]
        base, mtype = _strip_muni_type(raw_name)
        if (c, f"{base} {mtype}".strip()) in self._aliases:
            return self._aliases[(c, f"{base} {mtype}".strip())]
        if (c, base) in self._aliases and not mtype:
            return self._aliases[(c, base)]
        if mtype and (c, base, mtype) in self._by_base_type:
            return self._by_base_type[(c, base, mtype)]
        # Also try replacing "mt " <-> "mount ", "pt " <-> "point ", "s " <-> "south ", "n " <-> "north ", "w " <-> "west ", "e " <-> "east "
        variants = [base]
        for a, b in (
            ("mt ", "mount "),
            ("mount ", "mt "),
            ("pt ", "point "),
            ("point ", "pt "),
            ("s ", "south "),
            ("n ", "north "),
            ("w ", "west "),
            ("e ", "east "),
            ("so ", "south "),
            ("no ", "north "),
            ("-", " "),
            ("'", ""),
        ):
            if a in base:
                variants.append(base.replace(a, b))
        for v in variants:
            if mtype and (c, v, mtype) in self._by_base_type:
                return self._by_base_type[(c, v, mtype)]
            hits = self._by_base.get((c, v), [])
            if len(hits) == 1:
                return hits[0]
            compact = re.sub(r"[^a-z0-9]", "", v)
            chits = self._by_compact.get((c, compact), [])
            if len(chits) == 1:
                return chits[0]
        return None


def _safe_acs_num(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        x = float(val)
    except (TypeError, ValueError):
        return float("nan")
    if x < -1e6:
        return float("nan")
    return x


def parse_tax_rates_2025() -> dict[tuple[str, str], tuple[float, float]]:
    """Parse 2025 General & Effective Tax Rates from NJ Division of Taxation PDF.

    Returns mapping ``(COUNTY, district_name_raw) -> (general_rate, effective_rate)``.
    """
    out: dict[tuple[str, str], tuple[float, float]] = {}
    county: str | None = None
    county_re = re.compile(r"^([A-Za-z ]+)\s+County$", re.IGNORECASE)
    row_re = re.compile(r"^(.+?)\s+(\d+\.\d{3})\s+(\d+\.\d{3})$")
    with pdfplumber.open(TAX_RATES_2025_PDF) as pdf:
        for pg in pdf.pages[1:]:  # page 1 is explanatory cover
            for ln in (pg.extract_text() or "").splitlines():
                s = ln.strip()
                if not s:
                    continue
                if cm := county_re.match(s):
                    cand = cm.group(1).strip().upper()
                    if cand in COUNTY_FIPS:
                        county = cand
                    continue
                if county is None:
                    continue
                if rm := row_re.match(s):
                    dist_name = rm.group(1).strip()
                    if dist_name.upper().startswith(("DISTRICT", "COUNTY")):
                        continue
                    out[(county, dist_name)] = (float(rm.group(2)), float(rm.group(3)))
    return out


def parse_avg_res_stat(path: Path, has_tax_bill: bool) -> dict[str, dict[str, float]]:
    """Parse NJ Division of Taxation Average Residential Statistics PDF by 4-digit MUN_CODE."""
    out: dict[str, dict[str, float]] = {}
    if has_tax_bill:
        pat = re.compile(
            r"^(\d{4})\s+.+?\s+([\d,]+)\s+\$([\d,]+)\s+\$([\d,]+)\s+([\d,]+)\s+\$([\d,\.]+)$"
        )
    else:
        pat = re.compile(
            r"^(\d{4})\s+.+?\s+([\d,]+)\s+\$([\d,]+)\s+([\d,]+)\s+\$([\d,\.]+)$"
        )
    with pdfplumber.open(path) as pdf:
        for pg in pdf.pages:
            for ln in (pg.extract_text() or "").splitlines():
                s = ln.strip()
                m = pat.match(s)
                if not m:
                    continue
                code = m.group(1)
                if has_tax_bill:
                    sales_n = int(m.group(5).replace(",", ""))
                    sales_p = float(m.group(6).replace(",", ""))
                    out[code] = {
                        "res_line_items": float(int(m.group(2).replace(",", ""))),
                        "avg_assessment": float(int(m.group(3).replace(",", ""))),
                        "avg_tax_bill": float(int(m.group(4).replace(",", ""))),
                        "sales_count": float(sales_n),
                        "avg_sales_price": sales_p if sales_n > 0 else float("nan"),
                    }
                else:
                    sales_n = int(m.group(4).replace(",", ""))
                    sales_p = float(m.group(5).replace(",", ""))
                    out[code] = {
                        "sales_count_2026": float(sales_n),
                        "avg_sales_price_2026": sales_p
                        if sales_n > 0
                        else float("nan"),
                    }
    return out


def build_crosswalk_and_covariates() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the 564-municipality crosswalk + ACS 2024 + utility + tax covariates."""
    njgin = json.loads(NJ_MUNIS_GEOJSON.read_text(encoding="utf-8"))
    raw_feats: list[dict[str, Any]] = njgin["features"]

    # Merge Pine Valley (0429) geometry into Pine Hill (0428) per Jan 1, 2022 merger
    pine_valley_geom: dict[str, Any] | None = None
    feats_564: list[dict[str, Any]] = []
    for f in raw_feats:
        code = str(f["properties"]["MUN_CODE"]).zfill(4)
        if code == "0429":
            pine_valley_geom = f["geometry"]
            continue
        feats_564.append(f)
    if pine_valley_geom is not None:
        for f in feats_564:
            if str(f["properties"]["MUN_CODE"]).zfill(4) == "0428":
                g_ph = f["geometry"]
                ph_polys = (
                    [g_ph["coordinates"]]
                    if g_ph["type"] == "Polygon"
                    else list(g_ph["coordinates"])
                )
                pv_polys = (
                    [pine_valley_geom["coordinates"]]
                    if pine_valley_geom["type"] == "Polygon"
                    else list(pine_valley_geom["coordinates"])
                )
                f["geometry"] = {
                    "type": "MultiPolygon",
                    "coordinates": ph_polys + pv_polys,
                }
                f["properties"]["SQ_MILES"] = float(f["properties"]["SQ_MILES"]) + 0.99
                break

    if len(feats_564) != 564:
        raise ValueError(
            f"Expected 564 municipalities after Pine Valley merge, got {len(feats_564)}"
        )

    utilities = _assign_electric_utilities(feats_564)

    # Parse ACS 2024 5-year estimates keyed by 10-digit GEOID
    acs_raw = json.loads(ACS_2024_JSON.read_text(encoding="utf-8"))
    hdr: list[str] = acs_raw[0]
    idx = {k: i for i, k in enumerate(hdr)}
    acs_by_geoid: dict[str, dict[str, Any]] = {}
    for row in acs_raw[1:]:
        if row[idx["county subdivision"]] == "00000":
            continue
        geoid = (
            f"{row[idx['state']]}{row[idx['county']]}{row[idx['county subdivision']]}"
        )
        pop = _safe_acs_num(row[idx["B01003_001E"]])
        race_tot = _safe_acs_num(row[idx["B03002_001E"]])
        nat_tot = _safe_acs_num(row[idx["B05002_001E"]])
        edu_tot = _safe_acs_num(row[idx["B15003_001E"]])
        occ_tot = _safe_acs_num(row[idx["B25003_001E"]])
        wrk_tot = _safe_acs_num(row[idx["B08007_001E"]])
        tr_tot = _safe_acs_num(row[idx["B08301_001E"]])
        cm_tot = _safe_acs_num(row[idx["B08303_001E"]])

        ba_plus = sum(
            _safe_acs_num(row[idx[c]])
            for c in ("B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E")
        )
        comm60 = _safe_acs_num(row[idx["B08303_012E"]]) + _safe_acs_num(
            row[idx["B08303_013E"]]
        )

        def _pct(num: float, den: float) -> float:
            return (
                num / den * 100.0 if (den > 0 and not np.isnan(num)) else float("nan")
            )

        acs_by_geoid[geoid] = {
            "acs_name": str(row[idx["NAME"]]),
            "pop_2024": pop,
            "median_age": _safe_acs_num(row[idx["B01002_001E"]]),
            "white_pct": _pct(_safe_acs_num(row[idx["B03002_003E"]]), race_tot),
            "black_pct": _pct(_safe_acs_num(row[idx["B03002_004E"]]), race_tot),
            "asian_pct": _pct(_safe_acs_num(row[idx["B03002_006E"]]), race_tot),
            "hispanic_pct": _pct(_safe_acs_num(row[idx["B03002_012E"]]), race_tot),
            "foreign_born_pct": _pct(_safe_acs_num(row[idx["B05002_013E"]]), nat_tot),
            "college_pct": _pct(ba_plus, edu_tot),
            "median_income": _safe_acs_num(row[idx["B19013_001E"]]),
            "median_home_value": _safe_acs_num(row[idx["B25077_001E"]]),
            "median_rent": _safe_acs_num(row[idx["B25064_001E"]]),
            "owner_occ_pct": _pct(_safe_acs_num(row[idx["B25003_002E"]]), occ_tot),
            "out_of_state_commute_pct": _pct(
                _safe_acs_num(row[idx["B08007_005E"]]), wrk_tot
            ),
            "transit_pct": _pct(_safe_acs_num(row[idx["B08301_010E"]]), tr_tot),
            "wfh_pct": _pct(_safe_acs_num(row[idx["B08301_021E"]]), tr_tot),
            "commute_60plus_pct": _pct(comm60, cm_tot),
        }

    # Build base crosswalk rows
    avg_res_25 = parse_avg_res_stat(AVG_RES_2025_PDF, has_tax_bill=True)
    avg_res_26 = parse_avg_res_stat(AVG_RES_2026_PDF, has_tax_bill=False)

    rows: list[dict[str, Any]] = []
    for f in feats_564:
        p = f["properties"]
        code = str(p["MUN_CODE"]).zfill(4)
        geoid = str(p["CENSUS2010"]).strip()
        county = str(p["COUNTY"]).strip().upper()
        mun_label = str(p["MUN_LABEL"]).strip()
        mun_type = str(p["MUN_TYPE"]).strip()
        sq_miles = float(p["SQ_MILES"])
        lon, lat = _geometry_representative_point(f["geometry"])
        arch_key, arch_label, arch_color = ARCHETYPE_BY_COUNTY[county]

        # Short display name (keeps type suffix when county has same-name pair)
        mun_short = re.sub(
            r"\s+(?:Township|Borough|Village|Town)$", "", mun_label
        ).strip()
        acs = acs_by_geoid.get(geoid)
        if acs is None:
            raise ValueError(
                f"Missing ACS 2024 match for {county} {mun_label} ({geoid})"
            )

        pop = float(acs["pop_2024"])
        density = pop / sq_miles if sq_miles > 0 else float("nan")
        r25 = avg_res_25.get(code, {})
        r26 = avg_res_26.get(code, {})

        rows.append(
            {
                "mun_code": code,
                "geoid": geoid,
                "county": county,
                "county_fips": COUNTY_FIPS[county],
                "archetype_key": arch_key,
                "archetype_label": arch_label,
                "archetype_color": arch_color,
                "mun_label": mun_label,
                "mun_short": mun_short,
                "mun_njgin": str(p["MUN"]).strip(),
                "mun_type": mun_type,
                "sq_miles": sq_miles,
                "pop_density": density,
                "centroid_lon": round(lon, 5),
                "centroid_lat": round(lat, 5),
                "electric_utility": utilities[code],
                **acs,
                "avg_tax_bill_2025": r25.get("avg_tax_bill", float("nan")),
                "avg_sales_price_2025": r25.get("avg_sales_price", float("nan")),
                "avg_sales_price_2026": r26.get("avg_sales_price_2026", float("nan")),
            }
        )

    df = pd.DataFrame(rows).sort_values("mun_code").reset_index(drop=True)

    # Disambiguate mun_short for same-county pairs (e.g., Freehold Boro vs Freehold Twp)
    dup_mask = df.duplicated(subset=["county", "mun_short"], keep=False)
    df.loc[dup_mask, "mun_short"] = df.loc[dup_mask, "mun_label"]

    # Join 2025 Effective & General Property Tax Rates via MuniResolver
    resolver = MuniResolver(df)
    tax_rates = parse_tax_rates_2025()
    gtr_by_code: dict[str, float] = {}
    etr_by_code: dict[str, float] = {}
    unmatched_tax: list[tuple[str, str]] = []
    for (cnty, raw_dist), (gtr, etr) in tax_rates.items():
        code_hit = resolver.resolve(cnty, raw_dist)
        if code_hit is None:
            unmatched_tax.append((cnty, raw_dist))
            continue
        gtr_by_code[code_hit] = gtr
        etr_by_code[code_hit] = etr
    if unmatched_tax:
        raise ValueError(
            f"Unmatched tax-rate districts ({len(unmatched_tax)}): {unmatched_tax[:10]}"
        )
    df["general_tax_rate_2025"] = df["mun_code"].map(gtr_by_code)
    df["effective_tax_rate_2025"] = df["mun_code"].map(etr_by_code)

    geo_564 = {"type": "FeatureCollection", "features": feats_564}
    return df, geo_564


def _as_int(val: Any) -> int:
    return int(val)


def _sparse_row_nums(
    raw_prefix: str,
    expected_nums: list[int],
    rows_by_y: dict[int, list[dict[str, Any]]],
    col_centers: list[float],
    n_cols: int,
) -> list[int] | None:
    if not col_centers:
        return None
    prefix_toks = raw_prefix.lower().split()
    for y_words in rows_by_y.values():
        y_words.sort(key=lambda w: float(w["x0"]))
        txt_all = " ".join(str(w["text"]).lower() for w in y_words)
        if all(t in txt_all for t in prefix_toks):
            num_ws = [
                w
                for w in y_words
                if re.fullmatch(r"[\d,]+", str(w["text"])) and float(w["x0"]) > 150.0
            ]
            got_nums = [int(str(nw["text"]).replace(",", "")) for nw in num_ws]
            if got_nums != expected_nums:
                continue
            aligned = [0] * n_cols
            for nw in num_ws:
                xc = 0.5 * (float(nw["x0"]) + float(nw["x1"]))
                best_c = min(
                    range(n_cols), key=lambda c_idx: abs(col_centers[c_idx] - xc)
                )
                aligned[best_c] = int(str(nw["text"]).replace(",", ""))
            return aligned
    return None


def _is_non_muni(name: str) -> bool:
    s = name.strip()
    if not s:
        return True
    return any(pat.search(s) for pat in NON_MUNI_PATTERNS)


def _municipal_pdf_path(year: int, fname: str) -> Path:
    legacy = RAW / str(year) / fname
    if legacy.exists():
        return legacy
    return RAW / str(year) / "municipal" / fname


def _parse_county_contest_pdf(
    county: str,
    path: Path,
    resolver: MuniResolver,
    dem_col: int,
    rep_col: int,
    min_cols: int,
) -> tuple[dict[str, tuple[int, int, int]], tuple[int, int, int]]:
    """Parse a certified NJ DOS county municipal contest PDF.

    Returns ``(by_mun_code, (non_muni_dem, non_muni_rep, non_muni_tot))``.
    """
    by_code: dict[str, list[int]] = {}
    non_muni = [0, 0, 0]
    row_re = re.compile(r"^(.+?)\s+((?:[\d,]+\s+)+[\d,]+)$")
    unmatched: list[str] = []

    with pdfplumber.open(path) as pdf:
        for pg in pdf.pages:
            for ln in (pg.extract_text() or "").splitlines():
                s = ln.strip()
                if not s:
                    continue
                m = row_re.match(s)
                if not m:
                    continue
                raw_name = m.group(1).strip()
                # Skip date headers like "November 3, 2026"
                if re.match(
                    r"^(?:November|October|December|January)\b", raw_name, re.IGNORECASE
                ):
                    continue
                nums = [
                    int(x.replace(",", "")) for x in re.findall(r"[\d,]+", m.group(2))
                ]
                is_nm = _is_non_muni(raw_name)
                if not is_nm and len(nums) < min_cols:
                    continue
                if len(nums) < 2:
                    continue
                # Skip county total line (we reconcile against statewide PDFs independently)
                if (
                    re.match(
                        r"^(?:county\s+total|total\b|"
                        + re.escape(county)
                        + r"\s+totals?)",
                        raw_name,
                        re.IGNORECASE,
                    )
                    or raw_name.lower().endswith(" totals")
                    or raw_name.lower().endswith(" total")
                ):
                    continue
                dem = nums[dem_col] if dem_col < len(nums) else 0
                rep = nums[rep_col] if rep_col < len(nums) else 0
                tot = sum(nums)
                if is_nm:
                    non_muni[0] += dem
                    non_muni[1] += rep
                    non_muni[2] += tot
                    continue
                code = resolver.resolve(county, raw_name)
                if code is None:
                    unmatched.append(raw_name)
                    continue
                if code not in by_code:
                    by_code[code] = [0, 0, 0]
                by_code[code][0] += dem
                by_code[code][1] += rep
                by_code[code][2] += tot

    if unmatched:
        raise ValueError(
            f"{path.name} ({county}): unmatched municipalities: {unmatched}"
        )
    return (
        {k: (v[0], v[1], v[2]) for k, v in by_code.items()},
        (non_muni[0], non_muni[1], non_muni[2]),
    )


def _detect_dem_rep_cols(path: Path, dem_kw: str, rep_kw: str) -> tuple[int, int, int]:
    """Detect (dem_col_idx, rep_col_idx, n_candidates) from a county municipal PDF."""
    with pdfplumber.open(path) as pdf:
        txt = pdf.pages[0].extract_text() or ""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]

    # Find number of numeric columns from the first municipal data row
    num_counts: list[int] = []
    for ln in lines:
        m = re.match(r"^([A-Za-z][A-Za-z .'\-/]+?)\s+((?:[\d,]+\s+)+[\d,]+)$", ln)
        if m and not re.match(
            r"^(?:November|October|December)\b", m.group(1), re.IGNORECASE
        ):
            nums = re.findall(r"[\d,]+", m.group(2))
            if len(nums) >= 2:
                num_counts.append(len(nums))
                if len(num_counts) >= 5:
                    break
    if not num_counts:
        raise ValueError(f"{path.name}: could not detect candidate column count")
    n_cols = int(pd.Series(num_counts).mode().iloc[0])

    # In NJ DOS municipal PDFs, column 0 is Democratic and column 1 is Republican
    # in virtually all counties, EXCEPT some counties (e.g. Ocean, Morris, Sussex, etc.)
    # put Republican in column 0 and Democratic in column 1!
    # Check both normal text and reversed-rotated header text.
    header_blob = " ".join(lines[:30])
    # Check normal order
    d_pos = header_blob.lower().find(dem_kw.lower())
    r_pos = header_blob.lower().find(rep_kw.lower())
    if d_pos == -1 or r_pos == -1:
        # Rotated text appears reversed per line (e.g. "citarcomeD", "nacilbupeR")
        rev_blob = " ".join(ln[::-1] for ln in lines[:40])
        d_pos = rev_blob.lower().find(dem_kw.lower())
        r_pos = rev_blob.lower().find(rep_kw.lower())
    if d_pos == -1 or r_pos == -1:
        # Fallback to party names
        d_pos = header_blob.lower().find("democratic")
        r_pos = header_blob.lower().find("republican")
        if d_pos == -1 or r_pos == -1:
            rev_blob = " ".join(ln[::-1] for ln in lines[:40])
            d_pos = rev_blob.lower().find("democratic")
            r_pos = rev_blob.lower().find("republican")
    if d_pos == -1 or r_pos == -1:
        raise ValueError(f"{path.name}: could not detect DEM/REP column order")
    if d_pos < r_pos:
        return 0, 1, n_cols
    return 1, 0, n_cols


def parse_all_counties_contest(
    year: int,
    tmpl: str,
    dem_kw: str,
    rep_kw: str,
    resolver: MuniResolver,
    expected_county_df: pd.DataFrame,
    prefix: str,
) -> dict[str, tuple[int, int, int]]:
    """Parse all 21 county municipal PDFs for one statewide contest and reconcile 100%."""
    all_munis: dict[str, tuple[int, int, int]] = {}
    for county, slug in COUNTY_SLUGS.items():
        path = _municipal_pdf_path(year, tmpl.format(c=slug))
        dem_col, rep_col, n_cols = _detect_dem_rep_cols(path, dem_kw, rep_kw)
        munis, non_muni = _parse_county_contest_pdf(
            county, path, resolver, dem_col, rep_col, n_cols
        )
        got_d = sum(v[0] for v in munis.values()) + non_muni[0]
        got_r = sum(v[1] for v in munis.values()) + non_muni[1]
        got_t = sum(v[2] for v in munis.values()) + non_muni[2]
        exp_d = _as_int(expected_county_df.loc[county, f"{prefix}_dem"])
        exp_r = _as_int(expected_county_df.loc[county, f"{prefix}_rep"])
        exp_t = _as_int(expected_county_df.loc[county, f"{prefix}_total"])
        # If D and R were swapped (e.g. unusual rotated header layout), verify & swap cleanly
        if got_d == exp_r and got_r == exp_d and got_d != exp_d:
            munis = {k: (v[1], v[0], v[2]) for k, v in munis.items()}
            non_muni = (non_muni[1], non_muni[0], non_muni[2])
            got_d, got_r = got_r, got_d
        if (got_d, got_r, got_t) != (exp_d, exp_r, exp_t):
            raise ValueError(
                f"{prefix} {county} ({path.name}) reconciliation failed: "
                f"got ({got_d:,}, {got_r:,}, {got_t:,}) != expected ({exp_d:,}, {exp_r:,}, {exp_t:,})"
            )
        all_munis.update(munis)

    # Verified NJ DOS PDF erratum: 2025 Camden Governor PDF shifted the three Haddon
    # municipalities by one row (Haddon Heights=8,113, Haddon Twp=6,503, Haddonfield=4,176),
    # proven against 2025 Camden Ballots Cast PDF (Haddon Twp=8,155, Haddonfield=6,535,
    # Haddon Heights=4,199) and 2024/2026 counts.
    if (
        prefix == "gov25"
        and {"0416", "0417", "0418"}.issubset(all_munis)
        and all_munis["0418"][2] > all_munis["0416"][2] > all_munis["0417"][2]
    ):
        h_twp_val = all_munis["0418"]
        h_fld_val = all_munis["0416"]
        h_hts_val = all_munis["0417"]
        all_munis["0416"] = h_twp_val
        all_munis["0417"] = h_fld_val
        all_munis["0418"] = h_hts_val
        logger.info("applied verified erratum: 2025 Camden Gov Haddon trio un-shifted")
    return all_munis


def parse_all_counties_ballotscast(
    year: int,
    resolver: MuniResolver,
    expected_turnout: pd.DataFrame,
) -> dict[str, tuple[int, int, int, int]]:
    """Parse 21 certified Ballots Cast PDFs -> ``mun_code: (reg, cast, vbm, prov)``."""
    all_munis: dict[str, tuple[int, int, int, int]] = {}
    row_re = re.compile(r"^(.+?)\s+([\d,]+)\s+([\d,]+)\s+(\d+)%\s+([\d,]+)\s+([\d,]+)$")
    for county, slug in COUNTY_SLUGS.items():
        path = _municipal_pdf_path(
            year, f"{year}-official-general-result-ballotscast-{slug}.pdf"
        )
        by_code: dict[str, list[int]] = {}
        non_muni = [0, 0, 0, 0]
        unmatched: list[str] = []
        with pdfplumber.open(path) as pdf:
            for pg in pdf.pages:
                for ln in (pg.extract_text() or "").splitlines():
                    s = ln.strip()
                    m = row_re.match(s)
                    if not m:
                        continue
                    raw_name = m.group(1).strip()
                    if re.match(
                        r"^(?:county\s+total|total\b|"
                        + re.escape(county)
                        + r"\s+totals?)",
                        raw_name,
                        re.IGNORECASE,
                    ) or raw_name.lower().endswith((" totals", " total")):
                        continue
                    reg = int(m.group(2).replace(",", ""))
                    cast = int(m.group(3).replace(",", ""))
                    vbm = int(m.group(5).replace(",", ""))
                    prov = int(m.group(6).replace(",", ""))
                    if _is_non_muni(raw_name):
                        non_muni[0] += reg
                        non_muni[1] += cast
                        non_muni[2] += vbm
                        non_muni[3] += prov
                        continue
                    code = resolver.resolve(county, raw_name)
                    if code is None:
                        unmatched.append(raw_name)
                        continue
                    if code not in by_code:
                        by_code[code] = [0, 0, 0, 0]
                    by_code[code][0] += reg
                    by_code[code][1] += cast
                    by_code[code][2] += vbm
                    by_code[code][3] += prov
        if unmatched:
            raise ValueError(f"{path.name} ({county}): unmatched munis: {unmatched}")
        got_reg = sum(v[0] for v in by_code.values()) + non_muni[0]
        got_cast = sum(v[1] for v in by_code.values()) + non_muni[1]
        exp_reg = _as_int(expected_turnout.loc[county, "reg"])
        exp_cast = _as_int(expected_turnout.loc[county, "cast"])
        if got_reg != exp_reg or got_cast != exp_cast:
            logger.warning(
                "ballotscast %d %s: got reg=%d cast=%d vs turnout PDF reg=%d cast=%d",
                year,
                county,
                got_reg,
                got_cast,
                exp_reg,
                exp_cast,
            )
        for k, v in by_code.items():
            all_munis[k] = (v[0], v[1], v[2], v[3])

    # Verified NJ DOS PDF erratum: 2025 Burlington Ballots Cast PDF transposed Medford
    # Township (0320, ~12.8k ballots) and Medford Lakes Borough (0321, ~2.3k ballots),
    # proven against 2025 Burlington Gov (12,671 vs 2,293) and 2026 Ballots Cast.
    if (
        year == 2025
        and "0320" in all_munis
        and "0321" in all_munis
        and all_munis["0320"][1] < all_munis["0321"][1]
    ):
        all_munis["0320"], all_munis["0321"] = all_munis["0321"], all_munis["0320"]
        logger.info(
            "applied verified erratum: 2025 Burlington Ballots Cast Medford/Medford Lakes swap"
        )
    return all_munis


def parse_house26_municipal(
    resolver: MuniResolver,
    expected_districts: pd.DataFrame,
) -> tuple[dict[str, tuple[int, int, int, bool]], dict[str, list[str]]]:
    """Parse all 12 certified 2026 U.S. House district municipal PDFs.

    Returns:
      - ``by_code``: ``mun_code -> (dem, rep, total, is_fully_contested)``
      - ``cds_by_code``: ``mun_code -> sorted list of CDs (e.g. ['NJ-05', 'NJ-09'])``
    """
    acc: dict[str, list[int]] = {}
    cds_by_code: dict[str, set[str]] = defaultdict(set)
    county_hdr_re = re.compile(r"^([A-Za-z ]+)\s+County$", re.IGNORECASE)

    for dnum in range(1, 13):
        cd = f"NJ-{dnum:02d}"
        contested = dnum != 8
        path = (
            RAW
            / "2026"
            / "municipal"
            / f"2026-official-general-results-us-house-district{dnum}.pdf"
        )
        with pdfplumber.open(path) as pdf:
            lines = [
                ln.strip()
                for pg in pdf.pages
                for ln in (pg.extract_text() or "").splitlines()
                if ln.strip()
            ]
        # Detect candidate column count and DEM/REP column indices
        num_counts: list[int] = []
        for ln in lines:
            m = re.match(r"^([A-Za-z][A-Za-z .'\-/]+?)\s+((?:[\d,]+\s+)+[\d,]+)$", ln)
            if m and not re.match(
                r"^(?:November|Congressional|United)\b", m.group(1), re.IGNORECASE
            ):
                nums = re.findall(r"[\d,]+", m.group(2))
                if len(nums) >= 2:
                    num_counts.append(len(nums))
                    if len(num_counts) >= 6:
                        break
        n_cols = int(pd.Series(num_counts).mode().iloc[0])

        # Determine dem_col / rep_col from header text
        hdr_blob = " ".join(lines[:20]).lower()
        rev_blob = " ".join(ln[::-1] for ln in lines[:25]).lower()
        d_pos = hdr_blob.find("democratic")
        r_pos = hdr_blob.find("republican") if contested else 999999
        if d_pos == -1 or (contested and r_pos == -1):
            d_pos = rev_blob.find("democratic")
            r_pos = rev_blob.find("republican") if contested else 999999
        dem_col = 0 if d_pos < r_pos else 1
        rep_col = (1 - dem_col) if contested else -1

        row_re = re.compile(r"^(.+?)\s+((?:[\d,]+\s+)*[\d,]+)$")
        cur_county: str | None = None
        cd_d = cd_r = cd_t = 0
        cd_rows: list[tuple[str | None, int, int, int]] = []
        unmatched: list[tuple[str, str]] = []

        with pdfplumber.open(path) as pdf:
            for pg in pdf.pages:
                pg_lines = [
                    ln.strip()
                    for ln in (pg.extract_text() or "").splitlines()
                    if ln.strip()
                ]
                # Learn x-centers of the n_cols numeric columns from full rows on this page
                # so sparse rows with blank zero cells (e.g. "Federal Overseas 1") align accurately.
                words = pg.extract_words()
                rows_by_y: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for w in words:
                    rows_by_y[round(float(w["top"]) / 3.0)].append(w)
                col_xs_samples: list[list[float]] = []
                for y_words in rows_by_y.values():
                    y_words.sort(key=lambda w: float(w["x0"]))
                    num_ws = [
                        w for w in y_words if re.fullmatch(r"[\d,]+", str(w["text"]))
                    ]
                    if len(num_ws) == n_cols and float(num_ws[0]["x0"]) > 150.0:
                        col_xs_samples.append(
                            [0.5 * (float(w["x0"]) + float(w["x1"])) for w in num_ws]
                        )
                col_centers = (
                    [
                        float(np.median([s[i] for s in col_xs_samples]))
                        for i in range(n_cols)
                    ]
                    if col_xs_samples
                    else []
                )

                for ln in pg_lines:
                    if cm := county_hdr_re.match(ln):
                        cand = cm.group(1).strip().upper()
                        if cand in COUNTY_FIPS:
                            cur_county = cand
                        continue
                    if cur_county is None:
                        continue
                    m = row_re.match(ln)
                    if not m:
                        continue
                    raw_name = m.group(1).strip()
                    if re.match(
                        r"^(?:November|October|December|January)\b",
                        raw_name,
                        re.IGNORECASE,
                    ):
                        continue
                    if re.match(
                        r"^(?:district\s+total|county\s+total|total\b|"
                        + re.escape(cur_county)
                        + r"\s+totals?)",
                        raw_name,
                        re.IGNORECASE,
                    ) or raw_name.lower().endswith((" totals", " total")):
                        continue
                    nums = [
                        int(x.replace(",", ""))
                        for x in re.findall(r"[\d,]+", m.group(2))
                    ]
                    is_nm = _is_non_muni(raw_name)
                    if not is_nm and len(nums) < n_cols:
                        continue
                    if len(nums) < 1:
                        continue
                    if is_nm and len(nums) < n_cols:
                        aligned = _sparse_row_nums(
                            raw_name, nums, rows_by_y, col_centers, n_cols
                        )
                        if aligned is not None:
                            nums = aligned
                    d_val = nums[dem_col] if dem_col < len(nums) else 0
                    r_val = (
                        nums[rep_col] if (rep_col >= 0 and rep_col < len(nums)) else 0
                    )
                    t_val = sum(nums)
                    cd_d += d_val
                    cd_r += r_val
                    cd_t += t_val
                    if is_nm:
                        cd_rows.append((None, d_val, r_val, t_val))
                        continue
                    code = resolver.resolve(cur_county, raw_name)
                    if code is None:
                        unmatched.append((cur_county, raw_name))
                        continue
                    cd_rows.append((code, d_val, r_val, t_val))

        if unmatched:
            raise ValueError(f"{path.name}: unmatched munis: {unmatched}")

        exp_d = _as_int(expected_districts.loc[cd, "dem"])
        exp_r = _as_int(expected_districts.loc[cd, "rep"])
        exp_t = _as_int(expected_districts.loc[cd, "total"])
        if contested and cd_d == exp_r and cd_r == exp_d and cd_d != exp_d:
            cd_rows = [(c, r_v, d_v, t_v) for c, d_v, r_v, t_v in cd_rows]
            cd_d, cd_r = cd_r, cd_d
        if (cd_d, cd_r, cd_t) != (exp_d, exp_r, exp_t):
            raise ValueError(
                f"House 2026 {cd} reconciliation failed: "
                f"got ({cd_d:,}, {cd_r:,}, {cd_t:,}) != expected ({exp_d:,}, {exp_r:,}, {exp_t:,})"
            )

        for code, d_v, r_v, t_v in cd_rows:
            if code is None:
                continue
            # Verified NJ DOS PDF errata in 2026 U.S. House municipal PDFs:
            # 1. NJ-06 (Monmouth): Neptune Twp (1335) and Neptune City (1336) transposed
            #    (1,808 vs 11,134; proven against 2026 Monmouth Senate 11,171 vs 1,815).
            if cd == "NJ-06" and code == "1335" and t_v < 3000:
                code = "1336"
            elif cd == "NJ-06" and code == "1336" and t_v > 5000:
                code = "1335"
            # 2. NJ-02 (Ocean): Seaside Park's NJ-02 precinct (343 votes) mislabeled as
            #    Seaside Heights (1527); proven against Ocean Clarity ENR (Seaside Park =
            #    823 NJ-04 + 343 NJ-02 = 1,166; Seaside Heights = 524, 100% NJ-04).
            if cd == "NJ-02" and code == "1527":
                code = "1528"
            cds_by_code[code].add(cd)
            if contested:
                if code not in acc:
                    acc[code] = [0, 0, 0]
                acc[code][0] += d_v
                acc[code][1] += r_v
                acc[code][2] += t_v

    by_code: dict[str, tuple[int, int, int, bool]] = {}
    for code, cd_set in cds_by_code.items():
        fully_contested = "NJ-08" not in cd_set
        vals = acc.get(code, [0, 0, 0])
        by_code[code] = (vals[0], vals[1], vals[2], fully_contested)
    return by_code, {k: sorted(v) for k, v in cds_by_code.items()}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from src.turnout_story import parse_turnout_pdf

    cw, _ = build_crosswalk_and_covariates()
    logger.info(
        "built 564-municipality crosswalk with ACS 2024, utilities, and tax rates"
    )
    resolver = MuniResolver(cw)

    cm = pd.read_csv(PROCESSED / "county_margins.csv").set_index("county")
    h26_dist = pd.read_csv(PROCESSED / "house26_district_totals.csv").set_index("cd")
    t25 = parse_turnout_pdf(2025)
    t26 = parse_turnout_pdf(2026)

    pres20 = parse_all_counties_contest(
        2020,
        "2020-official-general-results-president-{c}.pdf",
        "biden",
        "trump",
        resolver,
        cm,
        "pres20",
    )
    sen20 = parse_all_counties_contest(
        2020,
        "2020-official-general-results-us-senate-{c}.pdf",
        "booker",
        "mehta",
        resolver,
        cm,
        "sen20",
    )
    pres24 = parse_all_counties_contest(
        2024,
        "2024-official-general-results-president-{c}.pdf",
        "harris",
        "trump",
        resolver,
        cm,
        "pres24",
    )
    gov25 = parse_all_counties_contest(
        2025,
        "2025-official-general-results-governor-{c}.pdf",
        "sherrill",
        "ciattarelli",
        resolver,
        cm,
        "gov25",
    )
    sen26 = parse_all_counties_contest(
        2026,
        "2026-official-general-results-us-senate-{c}.pdf",
        "booker",
        "murphy",
        resolver,
        cm,
        "sen26",
    )
    bc25 = parse_all_counties_ballotscast(2025, resolver, t25)
    bc26 = parse_all_counties_ballotscast(2026, resolver, t26)
    h26, cds_map = parse_house26_municipal(resolver, h26_dist)

    logger.info(
        "parsed all 564-town contests: pres20=%d sen20=%d pres24=%d gov25=%d sen26=%d h26=%d bc25=%d bc26=%d",
        len(pres20),
        len(sen20),
        len(pres24),
        len(gov25),
        len(sen26),
        len(h26),
        len(bc25),
        len(bc26),
    )

    # Assemble panel
    df = cw.copy()
    for prefix, mp in (
        ("pres20", pres20),
        ("sen20", sen20),
        ("pres24", pres24),
        ("gov25", gov25),
        ("sen26", sen26),
    ):
        df[f"{prefix}_dem"] = df["mun_code"].map(lambda c, m=mp: m.get(c, (0, 0, 0))[0])
        df[f"{prefix}_rep"] = df["mun_code"].map(lambda c, m=mp: m.get(c, (0, 0, 0))[1])
        df[f"{prefix}_total"] = df["mun_code"].map(
            lambda c, m=mp: m.get(c, (0, 0, 0))[2]
        )
        df[f"{prefix}_margin"] = np.where(
            df[f"{prefix}_total"] > 0,
            (df[f"{prefix}_dem"] - df[f"{prefix}_rep"]) / df[f"{prefix}_total"] * 100.0,
            np.nan,
        )

    df["cds_2026"] = df["mun_code"].map(lambda c: "+".join(cds_map.get(c, [])))
    df["house26_contested"] = df["mun_code"].map(
        lambda c: h26[c][3] if c in h26 else False
    )
    df["house26_dem"] = df["mun_code"].map(lambda c: h26[c][0] if c in h26 else 0)
    df["house26_rep"] = df["mun_code"].map(lambda c: h26[c][1] if c in h26 else 0)
    df["house26_total"] = df["mun_code"].map(lambda c: h26[c][2] if c in h26 else 0)
    df["house26_margin"] = np.where(
        df["house26_contested"] & (df["house26_total"] > 0),
        (df["house26_dem"] - df["house26_rep"]) / df["house26_total"] * 100.0,
        np.nan,
    )
    df["sen_minus_house_2026"] = np.where(
        df["house26_contested"],
        df["sen26_margin"] - df["house26_margin"],
        np.nan,
    )

    for yr, bmap in ((25, bc25), (26, bc26)):
        df[f"reg_{yr}"] = df["mun_code"].map(
            lambda c, m=bmap: m.get(c, (0, 0, 0, 0))[0]
        )
        df[f"cast_{yr}"] = df["mun_code"].map(
            lambda c, m=bmap: m.get(c, (0, 0, 0, 0))[1]
        )
        df[f"vbm_{yr}"] = df["mun_code"].map(
            lambda c, m=bmap: m.get(c, (0, 0, 0, 0))[2]
        )
        df[f"prov_{yr}"] = df["mun_code"].map(
            lambda c, m=bmap: m.get(c, (0, 0, 0, 0))[3]
        )
        df[f"turnout_{yr}_pct"] = np.where(
            df[f"reg_{yr}"] > 0, df[f"cast_{yr}"] / df[f"reg_{yr}"] * 100.0, np.nan
        )
        df[f"vbm_{yr}_share_pct"] = np.where(
            df[f"cast_{yr}"] > 0, df[f"vbm_{yr}"] / df[f"cast_{yr}"] * 100.0, np.nan
        )

    # Swings & turnout retention
    df["swing_pres20_to_pres24"] = df["pres24_margin"] - df["pres20_margin"]
    df["swing_pres24_to_gov25"] = df["gov25_margin"] - df["pres24_margin"]
    df["swing_gov25_to_sen26"] = df["sen26_margin"] - df["gov25_margin"]
    df["swing_gov25_to_house26"] = df["house26_margin"] - df["gov25_margin"]
    df["swing_pres24_to_sen26"] = df["sen26_margin"] - df["pres24_margin"]
    df["swing_sen20_to_sen26"] = df["sen26_margin"] - df["sen20_margin"]
    df["turnout_change_25_to_26"] = df["turnout_26_pct"] - df["turnout_25_pct"]
    df["ret_d_25_to_26_pct"] = np.where(
        df["gov25_dem"] > 0, df["sen26_dem"] / df["gov25_dem"] * 100.0, np.nan
    )
    df["ret_r_25_to_26_pct"] = np.where(
        df["gov25_rep"] > 0, df["sen26_rep"] / df["gov25_rep"] * 100.0, np.nan
    )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    crosswalk_cols = [
        "mun_code",
        "geoid",
        "county",
        "county_fips",
        "archetype_key",
        "archetype_label",
        "mun_label",
        "mun_short",
        "mun_type",
        "cds_2026",
        "electric_utility",
        "sq_miles",
        "centroid_lon",
        "centroid_lat",
    ]
    df[crosswalk_cols].to_csv(OUT_CROSSWALK_CSV, index=False)
    df.to_csv(OUT_PANEL_CSV, index=False, float_format="%.3f")
    logger.info(
        "wrote %s and %s (%d municipalities)",
        OUT_CROSSWALK_CSV.name,
        OUT_PANEL_CSV.name,
        len(df),
    )


if __name__ == "__main__":
    main()
