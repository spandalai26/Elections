"""Build the Ocean County 2020-2026 municipal & 418-precinct story dataset and GeoJSON.

Combines:
- 2026 Ocean County Clarity ENR precinct totals (``ocean_127556_v387270_all.json``),
  reconciled 100% against ``ocean_127556_v387270_summary.json`` for U.S. Senate,
  U.S. House (NJ-02 + NJ-04), and Board of County Commissioners.
- 2026 Ocean County Clarity ENR precinct geometry
  (``ocean_127556_v387270_precincts_map.json``), decoded from Google Encoded
  Polylines into standard GeoJSON polygons for all 418 physical precincts.
- 2020 Ocean County Clarity ENR precinct totals (``ocean_106715_v272713_all.json``),
  reconciled against ``ocean_106715_v272713_summary.json`` for President, U.S. Senate
  (Booker v. Mehta), and U.S. House.
- 2024 President, 2024 U.S. Senate, and 2025 Governor certified municipal PDFs from
  the NJ Division of Elections, reconciled against county totals.

Outputs:
- ``data/processed/ocean_2026_precincts.csv`` (420 rows: 418 precincts + 2 Overseas)
- ``data/processed/ocean_municipal_2020_2026.csv`` (33 municipalities + Overseas)
- ``outputs/ocean_2026_precincts.geojson`` (418 GeoJSON features)
- ``docs/data/ocean_story_data.json`` (compact summary JSON for the GitHub Pages story)
- ``docs/data/ocean_precincts.geojson`` (418-precinct GeoJSON loaded independently by the map)

Run: uv run python -m src.ocean_story
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pdfplumber

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
DOCS_DATA = ROOT / "docs" / "data"

OCEAN_2026_ALL = RAW / "2026" / "clarity" / "ocean_127556_v387270_all.json"
OCEAN_2026_SUMMARY = RAW / "2026" / "clarity" / "ocean_127556_v387270_summary.json"
OCEAN_2026_MAP = RAW / "2026" / "clarity" / "ocean_127556_v387270_precincts_map.json"
OCEAN_2020_ALL = RAW / "2020" / "clarity" / "ocean_106715_v272713_all.json"
OCEAN_2020_SUMMARY = RAW / "2020" / "clarity" / "ocean_106715_v272713_summary.json"
OCEAN_2024_PRES_PDF = RAW / "2024" / "2024-official-general-results-president-ocean.pdf"
OCEAN_2024_SEN_PDF = RAW / "2024" / "2024-official-general-results-us-senate-ocean.pdf"
OCEAN_2025_GOV_PDF = RAW / "2025" / "2025-official-general-results-governor-ocean.pdf"
SEN_VS_HOUSE_CSV = PROCESSED / "sen26_vs_house26_county.csv"

OUT_PRECINCTS_CSV = PROCESSED / "ocean_2026_precincts.csv"
OUT_MUNICIPAL_CSV = PROCESSED / "ocean_municipal_2020_2026.csv"
OUT_GEOJSON = OUTPUTS / "ocean_2026_precincts.geojson"
OUT_WEB_JSON = DOCS_DATA / "ocean_story_data.json"
OUT_WEB_GEOJSON = DOCS_DATA / "ocean_precincts.geojson"

OCEAN_MUNICIPALITIES: tuple[str, ...] = (
    "Barnegat",
    "Barnegat Light",
    "Bay Head",
    "Beach Haven",
    "Beachwood",
    "Berkeley",
    "Brick",
    "Eagleswood",
    "Harvey Cedars",
    "Island Heights",
    "Jackson",
    "Lacey",
    "Lakehurst",
    "Lakewood",
    "Lavallette",
    "Little Egg Harbor",
    "Long Beach",
    "Manchester",
    "Mantoloking",
    "Ocean",
    "Ocean Gate",
    "Pine Beach",
    "Plumsted",
    "Point Pleasant",
    "Point Pleasant Beach",
    "Seaside Heights",
    "Seaside Park",
    "Ship Bottom",
    "South Toms River",
    "Stafford",
    "Surf City",
    "Toms River",
    "Tuckerton",
)

TOP4_VAAD_CORRIDOR = ("Lakewood", "Jackson", "Toms River", "Manchester")

_NUM = r"\d+(?:,\d{3})*"


def _normalize_muni(raw: str) -> str:
    s = raw.strip()
    if s.startswith("Overseas"):
        return "Overseas"
    s = re.sub(
        r"\s+(?:W-\d+|Cong Dist \d+|District \d+|Dist \d+|Mail-In Ballot|Provisional).*$",
        "",
        s,
    ).strip()
    s = re.sub(r"\s+(?:Twp\.?|Boro\.?)$", "", s, flags=re.IGNORECASE).strip()
    if s == "Pt Pleasant Beach":
        return "Point Pleasant Beach"
    return s


def _normalize_precinct_name(raw: str) -> str:
    return raw.replace("Pt Pleasant Beach Dist ", "Pt Pleasant Beach District ")


def _margin(dem: int, rep: int, total: int) -> float:
    return (dem - rep) / total * 100.0 if total > 0 else 0.0


def decode_polyline(encoded: str) -> list[list[float]]:
    """Decode a Google Encoded Polyline string into GeoJSON [lon, lat] pairs."""
    coords: list[list[float]] = []
    idx = lat = lng = 0
    length = len(encoded)
    while idx < length:
        for is_lng in (False, True):
            shift = result = 0
            while True:
                b = ord(encoded[idx]) - 63
                idx += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if (result & 1) else (result >> 1)
            if is_lng:
                lng += delta
            else:
                lat += delta
        coords.append([round(lng / 1e5, 5), round(lat / 1e5, 5)])
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def parse_ocean_2026_precincts() -> pd.DataFrame:
    """Parse all 420 precinct/overseas entries from Ocean 2026 Clarity ALL.json."""
    summary: list[dict[str, Any]] = json.loads(OCEAN_2026_SUMMARY.read_text())
    sum_by_k = {c["K"]: c for c in summary}

    # Verify candidate index order in summary.json so positional indexing is guaranteed safe.
    assert (
        "MURPHY" in sum_by_k["0004"]["CH"][0] and "BOOKER" in sum_by_k["0004"]["CH"][1]
    )
    assert (
        "VAN DREW" in sum_by_k["0005"]["CH"][0]
        and "MULLOCK" in sum_by_k["0005"]["CH"][1]
    )
    assert "SMITH" in sum_by_k["0006"]["CH"][0] and "PEACE" in sum_by_k["0006"]["CH"][1]
    assert (
        "SADEGHI" in sum_by_k["0007"]["CH"][0] and "PHUA" in sum_by_k["0007"]["CH"][1]
    )

    all_contests: list[dict[str, Any]] = json.loads(OCEAN_2026_ALL.read_text())[
        "Contests"
    ]
    rows: list[dict[str, object]] = []
    for entry in all_contests:
        raw_name = str(entry["A"])
        if raw_name == "-1":
            continue
        c_map: dict[str, list[int]] = dict(zip(entry["C"], entry["V"], strict=True))
        sen_v = c_map["0004"]
        sen_rep, sen_dem, sen_tot = (
            int(sen_v[0]),
            int(sen_v[1]),
            sum(int(x) for x in sen_v),
        )

        if "0005" in c_map and "0006" in c_map:
            raise ValueError(f"{raw_name}: unexpected both NJ-02 and NJ-04")
        if "0005" in c_map:
            cd = "NJ-02"
            h_v = c_map["0005"]
        elif "0006" in c_map:
            cd = "NJ-04"
            h_v = c_map["0006"]
        else:
            raise ValueError(f"{raw_name}: missing House contest")
        hse_rep, hse_dem, hse_tot = int(h_v[0]), int(h_v[1]), sum(int(x) for x in h_v)

        comm_v = c_map.get("0007", [0, 0, 0])
        comm_rep = int(comm_v[0])
        comm_dem = int(comm_v[1])
        comm_tot = sum(int(x) for x in comm_v)

        muni = _normalize_muni(raw_name)
        if muni != "Overseas" and muni not in OCEAN_MUNICIPALITIES:
            raise ValueError(f"unexpected municipality {muni!r} from {raw_name!r}")

        sen_m = _margin(sen_dem, sen_rep, sen_tot)
        hse_m = _margin(hse_dem, hse_rep, hse_tot)
        comm_m = _margin(comm_dem, comm_rep, comm_tot) if comm_tot else float("nan")

        rows.append(
            {
                "precinct": _normalize_precinct_name(raw_name),
                "municipality": muni,
                "cd": cd,
                "sen26_dem": sen_dem,
                "sen26_rep": sen_rep,
                "sen26_total": sen_tot,
                "sen26_margin": sen_m,
                "house26_dem": hse_dem,
                "house26_rep": hse_rep,
                "house26_total": hse_tot,
                "house26_margin": hse_m,
                "comm26_dem": comm_dem,
                "comm26_rep": comm_rep,
                "comm26_total": comm_tot,
                "comm26_margin": comm_m,
                "sen_minus_house_margin": sen_m - hse_m,
                "sen_minus_comm_margin": sen_m - comm_m if comm_tot else float("nan"),
                "booker_d_surplus": sen_dem - hse_dem,
                "murphy_r_diff": sen_rep - hse_rep,
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values(["municipality", "precinct"])
        .reset_index(drop=True)
    )

    # Reconcile 100% against summary.json.
    for col_prefix, k_list in (
        ("sen26", ("0004",)),
        ("house26", ("0005", "0006")),
        ("comm26", ("0007",)),
    ):
        exp_rep = sum(int(sum_by_k[k]["V"][0]) for k in k_list)
        exp_dem = sum(int(sum_by_k[k]["V"][1]) for k in k_list)
        exp_tot = sum(sum(int(x) for x in sum_by_k[k]["V"]) for k in k_list)
        got = (
            int(df[f"{col_prefix}_dem"].sum()),
            int(df[f"{col_prefix}_rep"].sum()),
            int(df[f"{col_prefix}_total"].sum()),
        )
        if got != (exp_dem, exp_rep, exp_tot):
            raise ValueError(
                f"Ocean 2026 {col_prefix} reconciliation failed: {got} != {(exp_dem, exp_rep, exp_tot)}"
            )
    return df


def parse_ocean_2020_municipal() -> pd.DataFrame:
    """Aggregate Ocean 2020 Clarity ALL.json to the 33 municipalities."""
    summary: list[dict[str, Any]] = json.loads(OCEAN_2020_SUMMARY.read_text())
    sum_by_k = {c["K"]: c for c in summary}
    assert "TRUMP" in sum_by_k["1"]["CH"][0] and "BIDEN" in sum_by_k["1"]["CH"][1]
    assert "MEHTA" in sum_by_k["2"]["CH"][0] and "BOOKER" in sum_by_k["2"]["CH"][1]

    all_contests: list[dict[str, Any]] = json.loads(OCEAN_2020_ALL.read_text())[
        "Contests"
    ]
    acc: dict[str, dict[str, int]] = {
        m: {
            "pres20_dem": 0,
            "pres20_rep": 0,
            "pres20_total": 0,
            "sen20_dem": 0,
            "sen20_rep": 0,
            "sen20_total": 0,
            "house20_dem": 0,
            "house20_rep": 0,
            "house20_total": 0,
        }
        for m in OCEAN_MUNICIPALITIES
    }

    for entry in all_contests:
        raw_name = str(entry["A"])
        if raw_name == "-1":
            continue
        muni = _normalize_muni(raw_name)
        if muni not in acc:
            raise ValueError(
                f"2020 Ocean: unexpected municipality {muni!r} from {raw_name!r}"
            )
        c_map: dict[str, list[int]] = dict(zip(entry["C"], entry["V"], strict=True))
        d = acc[muni]
        if "1" in c_map:
            v = c_map["1"]
            d["pres20_rep"] += int(v[0])
            d["pres20_dem"] += int(v[1])
            d["pres20_total"] += sum(int(x) for x in v)
        if "2" in c_map:
            v = c_map["2"]
            d["sen20_rep"] += int(v[0])
            d["sen20_dem"] += int(v[1])
            d["sen20_total"] += sum(int(x) for x in v)
        for cid in ("3", "4", "5"):
            if cid in c_map:
                v = c_map[cid]
                d["house20_rep"] += int(v[0])
                d["house20_dem"] += int(v[1])
                d["house20_total"] += sum(int(x) for x in v)

    df = pd.DataFrame.from_dict(acc, orient="index")
    df.index.name = "municipality"
    for key in ("pres20", "sen20", "house20"):
        df[f"{key}_margin"] = (
            (df[f"{key}_dem"] - df[f"{key}_rep"]) / df[f"{key}_total"] * 100
        )

    # Reconcile against 2020 summary.json.
    for key, k_list in (
        ("pres20", ("1",)),
        ("sen20", ("2",)),
        ("house20", ("3", "4", "5")),
    ):
        exp_rep = sum(int(sum_by_k[k]["V"][0]) for k in k_list)
        exp_dem = sum(int(sum_by_k[k]["V"][1]) for k in k_list)
        exp_tot = sum(sum(int(x) for x in sum_by_k[k]["V"]) for k in k_list)
        got = (
            int(df[f"{key}_dem"].sum()),
            int(df[f"{key}_rep"].sum()),
            int(df[f"{key}_total"].sum()),
        )
        if got != (exp_dem, exp_rep, exp_tot):
            raise ValueError(
                f"Ocean 2020 {key} mismatch: {got} != {(exp_dem, exp_rep, exp_tot)}"
            )
    return df


def parse_nj_dos_ocean_municipal_pdf(
    path: Path, prefix: str, expected_cols: int
) -> pd.DataFrame:
    """Parse a certified NJ DOS Ocean County municipal table PDF (DEM col 0, REP col 1)."""
    row_re = re.compile(
        r"^(?P<label>[A-Za-z][A-Za-z .]+?)\s+(?P<nums>(?:"
        + _NUM
        + r"\s*){"
        + str(expected_cols)
        + r"})$"
    )
    rows: dict[str, dict[str, int]] = {}
    reported_total: list[int] | None = None
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for raw_ln in (page.extract_text() or "").splitlines():
                ln = raw_ln.strip()
                m = row_re.match(ln)
                if not m:
                    continue
                label = m.group("label").strip()
                nums = [int(x.replace(",", "")) for x in m.group("nums").split()]
                if label.upper() in ("TOTAL", "COUNTY TOTAL"):
                    reported_total = nums
                    continue
                muni = _normalize_muni(label)
                if muni not in OCEAN_MUNICIPALITIES:
                    raise ValueError(
                        f"{path.name}: unexpected muni {label!r} -> {muni!r}"
                    )
                rows[muni] = {
                    f"{prefix}_dem": nums[0],
                    f"{prefix}_rep": nums[1],
                    f"{prefix}_total": sum(nums),
                }

    if set(rows) != set(OCEAN_MUNICIPALITIES):
        missing = sorted(set(OCEAN_MUNICIPALITIES) - set(rows))
        raise ValueError(f"{path.name}: missing municipalities {missing}")
    if reported_total is None:
        raise ValueError(f"{path.name}: missing Total row")

    df = pd.DataFrame.from_dict(rows, orient="index").loc[list(OCEAN_MUNICIPALITIES)]
    df.index.name = "municipality"
    got = (
        int(df[f"{prefix}_dem"].sum()),
        int(df[f"{prefix}_rep"].sum()),
        int(df[f"{prefix}_total"].sum()),
    )
    exp = (reported_total[0], reported_total[1], sum(reported_total))
    if got != exp:
        raise ValueError(f"{path.name}: totals {got} != reported {exp}")
    df[f"{prefix}_margin"] = (
        (df[f"{prefix}_dem"] - df[f"{prefix}_rep"]) / df[f"{prefix}_total"] * 100
    )
    return df


def build_municipal_table(precincts: pd.DataFrame) -> pd.DataFrame:
    """Combine 2020, 2024, 2025, and 2026 Ocean County municipal results."""
    agg26 = precincts.groupby("municipality", as_index=True)[
        [
            "sen26_dem",
            "sen26_rep",
            "sen26_total",
            "house26_dem",
            "house26_rep",
            "house26_total",
            "comm26_dem",
            "comm26_rep",
            "comm26_total",
        ]
    ].sum()
    cds_by_muni = precincts.groupby("municipality")["cd"].apply(
        lambda s: ", ".join(sorted(set(s)))
    )
    agg26.insert(0, "cds", cds_by_muni)
    for key in ("sen26", "house26", "comm26"):
        agg26[f"{key}_margin"] = (
            (agg26[f"{key}_dem"] - agg26[f"{key}_rep"]) / agg26[f"{key}_total"] * 100
        )
    agg26["sen_minus_house_margin"] = agg26["sen26_margin"] - agg26["house26_margin"]
    agg26["sen_minus_comm_margin"] = agg26["sen26_margin"] - agg26["comm26_margin"]
    agg26["booker_d_surplus"] = agg26["sen26_dem"] - agg26["house26_dem"]
    agg26["murphy_r_diff"] = agg26["sen26_rep"] - agg26["house26_rep"]

    df20 = parse_ocean_2020_municipal()
    df24p = parse_nj_dos_ocean_municipal_pdf(OCEAN_2024_PRES_PDF, "pres24", 9)
    df24s = parse_nj_dos_ocean_municipal_pdf(OCEAN_2024_SEN_PDF, "sen24", 6)
    df25 = parse_nj_dos_ocean_municipal_pdf(OCEAN_2025_GOV_PDF, "gov25", 4)

    combined = agg26.join([df20, df24p, df24s, df25], how="left")
    combined["swing_sen20_to_sen26"] = (
        combined["sen26_margin"] - combined["sen20_margin"]
    )
    combined["swing_gov25_to_sen26"] = (
        combined["sen26_margin"] - combined["gov25_margin"]
    )
    combined["swing_gov25_to_house26"] = (
        combined["house26_margin"] - combined["gov25_margin"]
    )
    combined["sen20_minus_pres20"] = (
        combined["sen20_margin"] - combined["pres20_margin"]
    )
    combined["sen20_minus_house20"] = (
        combined["sen20_margin"] - combined["house20_margin"]
    )

    order = [*OCEAN_MUNICIPALITIES, "Overseas"]
    return combined.loc[order]


def build_precinct_geojson(precincts: pd.DataFrame) -> dict[str, Any]:
    """Build a 418-feature GeoJSON joining decoded Clarity polygons with 2026 votes."""
    raw_shapes: list[dict[str, Any]] = json.loads(OCEAN_2026_MAP.read_text())
    rings_by_name: dict[str, list[list[list[float]]]] = defaultdict(list)
    for item in raw_shapes:
        name = str(item["Name"])
        ring = decode_polyline(str(item["GCords"]))
        rings_by_name[name].append(ring)

    physical = precincts[precincts["municipality"] != "Overseas"].set_index("precinct")
    if set(physical.index) != set(rings_by_name):
        raise ValueError(
            f"Precinct geometry mismatch: extra_data={sorted(set(physical.index) - set(rings_by_name))}, "
            f"extra_map={sorted(set(rings_by_name) - set(physical.index))}"
        )

    features: list[dict[str, Any]] = []
    for name in sorted(physical.index):
        r = physical.loc[name]
        rings = rings_by_name[name]
        if len(rings) == 1:
            geom: dict[str, Any] = {"type": "Polygon", "coordinates": [rings[0]]}
        else:
            geom = {
                "type": "MultiPolygon",
                "coordinates": [[ring] for ring in rings],
            }
        features.append(
            {
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "p": name,
                    "m": str(r["municipality"]),
                    "cd": str(r["cd"]),
                    "sd": int(r["sen26_dem"]),
                    "sr": int(r["sen26_rep"]),
                    "st": int(r["sen26_total"]),
                    "sm": round(float(r["sen26_margin"]), 2),
                    "hd": int(r["house26_dem"]),
                    "hr": int(r["house26_rep"]),
                    "ht": int(r["house26_total"]),
                    "hm": round(float(r["house26_margin"]), 2),
                    "cd_d": int(r["comm26_dem"]),
                    "cd_r": int(r["comm26_rep"]),
                    "cd_t": int(r["comm26_total"]),
                    "cm": round(float(r["comm26_margin"]), 2),
                    "gap": round(float(r["sen_minus_house_margin"]), 2),
                    "cgap": round(float(r["sen_minus_comm_margin"]), 2),
                    "bs": int(r["booker_d_surplus"]),
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def build_web_bundle(muni_df: pd.DataFrame) -> dict[str, Any]:
    """Assemble compact summary JSON bundle for the GitHub Pages interactive Ocean County story."""
    c21 = pd.read_csv(SEN_VS_HOUSE_CSV)
    counties_payload: list[dict[str, Any]] = []
    for _, r in c21.iterrows():
        counties_payload.append(
            {
                "county": str(r["county"]).title(),
                "cds": str(r["cds"]),
                "uncontested": bool(r["has_uncontested_cd"]),
                "uncontested_share": round(float(r["uncontested_house_share_pct"]), 1),
                "gov25": round(float(r["gov25_margin"]), 2),
                "sen26": round(float(r["sen26_margin"]), 2),
                "house26": round(float(r["house26_margin"]), 2),
                "gap": None
                if pd.isna(r["sen_minus_house_margin"])
                else round(float(r["sen_minus_house_margin"]), 2),
                "booker_surplus": None
                if pd.isna(r["sen_minus_house_dem"])
                else int(r["sen_minus_house_dem"]),
                "murphy_diff": None
                if pd.isna(r["sen_minus_house_rep"])
                else int(r["sen_minus_house_rep"]),
                "swing25_sen": round(float(r["swing_gov25_to_sen26"]), 2),
                "swing25_house": None
                if pd.isna(r["swing_gov25_to_house26"])
                else round(float(r["swing_gov25_to_house26"]), 2),
            }
        )

    munis_payload: list[dict[str, Any]] = []
    for muni, r in muni_df.iterrows():
        if muni == "Overseas":
            continue
        munis_payload.append(
            {
                "muni": str(muni),
                "cds": str(r["cds"]),
                "corridor": str(muni) in TOP4_VAAD_CORRIDOR,
                "pres20": round(float(r["pres20_margin"]), 2),
                "sen20": round(float(r["sen20_margin"]), 2),
                "house20": round(float(r["house20_margin"]), 2),
                "pres24": round(float(r["pres24_margin"]), 2),
                "sen24": round(float(r["sen24_margin"]), 2),
                "gov25": round(float(r["gov25_margin"]), 2),
                "gov25_dem": int(r["gov25_dem"]),
                "gov25_rep": int(r["gov25_rep"]),
                "gov25_total": int(r["gov25_total"]),
                "sen20_dem": int(r["sen20_dem"]),
                "sen20_rep": int(r["sen20_rep"]),
                "sen20_total": int(r["sen20_total"]),
                "sen26": round(float(r["sen26_margin"]), 2),
                "sen26_dem": int(r["sen26_dem"]),
                "sen26_rep": int(r["sen26_rep"]),
                "sen26_total": int(r["sen26_total"]),
                "house26": round(float(r["house26_margin"]), 2),
                "house26_dem": int(r["house26_dem"]),
                "house26_rep": int(r["house26_rep"]),
                "house26_total": int(r["house26_total"]),
                "comm26": round(float(r["comm26_margin"]), 2),
                "gap": round(float(r["sen_minus_house_margin"]), 2),
                "booker_surplus": int(r["booker_d_surplus"]),
                "murphy_diff": int(r["murphy_r_diff"]),
                "swing25_sen": round(float(r["swing_gov25_to_sen26"]), 2),
                "swing25_house": round(float(r["swing_gov25_to_house26"]), 2),
                "swing20_sen": round(float(r["swing_sen20_to_sen26"]), 2),
            }
        )

    # Corridor vs. Rest-of-Ocean summary
    def _group_summary(label: str, subset: pd.DataFrame) -> dict[str, Any]:
        sd = int(subset["sen26_dem"].sum())
        sr = int(subset["sen26_rep"].sum())
        st = int(subset["sen26_total"].sum())
        hd = int(subset["house26_dem"].sum())
        hr = int(subset["house26_rep"].sum())
        ht = int(subset["house26_total"].sum())
        cd_d = int(subset["comm26_dem"].sum())
        cd_r = int(subset["comm26_rep"].sum())
        cd_t = int(subset["comm26_total"].sum())
        g_sub = subset.dropna(subset=["gov25_total"])

        def _hist_margin(prefix: str) -> float:
            d_sum = int(g_sub[f"{prefix}_dem"].sum())
            r_sum = int(g_sub[f"{prefix}_rep"].sum())
            t_sum = int(g_sub[f"{prefix}_total"].sum())
            return _margin(d_sum, r_sum, t_sum)

        sm = _margin(sd, sr, st)
        hm = _margin(hd, hr, ht)
        cm = _margin(cd_d, cd_r, cd_t)
        p20m = _hist_margin("pres20")
        s20m = _hist_margin("sen20")
        h20m = _hist_margin("house20")
        p24m = _hist_margin("pres24")
        s24m = _hist_margin("sen24")
        gm = _hist_margin("gov25")
        return {
            "label": label,
            "sen26_dem": sd,
            "sen26_rep": sr,
            "sen26_other": st - sd - sr,
            "sen26_total": st,
            "sen26": round(sm, 2),
            "house26_dem": hd,
            "house26_rep": hr,
            "house26_other": ht - hd - hr,
            "house26_total": ht,
            "house26": round(hm, 2),
            "comm26": round(cm, 2),
            "pres20": round(p20m, 2),
            "sen20": round(s20m, 2),
            "house20": round(h20m, 2),
            "pres24": round(p24m, 2),
            "sen24": round(s24m, 2),
            "gov25": round(gm, 2),
            "gap": round(sm - hm, 2),
            "booker_surplus": sd - hd,
            "murphy_diff": sr - hr,
            "swing25_sen": round(sm - gm, 2),
            "swing25_house": round(hm - gm, 2),
            "swing20_sen": round(sm - s20m, 2),
        }

    top4 = muni_df.loc[list(TOP4_VAAD_CORRIDOR)]
    rest = muni_df.drop(index=list(TOP4_VAAD_CORRIDOR))
    groups = [
        _group_summary("Lakewood", muni_df.loc[["Lakewood"]]),
        _group_summary("Jackson", muni_df.loc[["Jackson"]]),
        _group_summary("Toms River", muni_df.loc[["Toms River"]]),
        _group_summary("Manchester", muni_df.loc[["Manchester"]]),
        _group_summary("Top 4 Combined", top4),
        _group_summary("Other 29 Munis + Overseas", rest),
        _group_summary("Ocean County Total", muni_df),
    ]

    return {
        "counties": counties_payload,
        "municipalities": munis_payload,
        "groups": groups,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    precincts = parse_ocean_2026_precincts()
    muni_df = build_municipal_table(precincts)
    geojson = build_precinct_geojson(precincts)
    bundle = build_web_bundle(muni_df)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    DOCS_DATA.mkdir(parents=True, exist_ok=True)

    precincts.to_csv(OUT_PRECINCTS_CSV, index=False, float_format="%.2f")
    muni_df.to_csv(OUT_MUNICIPAL_CSV, float_format="%.2f")
    geojson_text = json.dumps(geojson, separators=(",", ":"))
    OUT_GEOJSON.write_text(geojson_text, encoding="utf-8")
    OUT_WEB_GEOJSON.write_text(geojson_text, encoding="utf-8")
    OUT_WEB_JSON.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    logger.info("wrote %s (%d rows)", OUT_PRECINCTS_CSV, len(precincts))
    logger.info("wrote %s (%d rows)", OUT_MUNICIPAL_CSV, len(muni_df))
    logger.info(
        "wrote %s (%d features, %d KB)",
        OUT_GEOJSON,
        len(geojson["features"]),
        OUT_GEOJSON.stat().st_size // 1024,
    )
    logger.info("wrote %s (%d KB)", OUT_WEB_JSON, OUT_WEB_JSON.stat().st_size // 1024)
    logger.info(
        "wrote %s (%d KB)", OUT_WEB_GEOJSON, OUT_WEB_GEOJSON.stat().st_size // 1024
    )

    # Print key Lakewood & top-precinct highlights
    lk = muni_df.loc["Lakewood"]
    logger.info(
        "Lakewood: Pres20 %+.2f | Sen20 %+.2f | Pres24 %+.2f | Sen24 %+.2f | Gov25 %+.2f | Hse26 %+.2f | Sen26 %+.2f | Gap %+.2f",
        lk["pres20_margin"],
        lk["sen20_margin"],
        lk["pres24_margin"],
        lk["sen24_margin"],
        lk["gov25_margin"],
        lk["house26_margin"],
        lk["sen26_margin"],
        lk["sen_minus_house_margin"],
    )
    top_p = precincts.nlargest(8, "sen_minus_house_margin")[
        [
            "precinct",
            "sen26_margin",
            "house26_margin",
            "sen_minus_house_margin",
            "booker_d_surplus",
        ]
    ]
    logger.info("Top 8 ticket-splitting precincts:\n%s", top_p.to_string(index=False))


if __name__ == "__main__":
    main()
