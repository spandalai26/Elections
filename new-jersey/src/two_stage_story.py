"""Build the Two-Stage Wave (2024 -> 2025 -> 2026) county story datasets and GeoJSON.

Combines:
- ``data/processed/county_margins.csv`` (all 21 NJ counties across 8 statewide contests:
  2017 Gov, 2020 Pres, 2020 Sen, 2021 Gov, 2024 Pres, 2024 Sen, 2025 Gov, 2026 Sen)
- ``data/processed/sen26_vs_house26_county.csv`` (2026 contested U.S. House margins &
  Senate-minus-House gaps, used to cross-check Stage 2 and flag Ocean's Vaad split)
- ``data/raw/geo/nj_counties_njgin.geojson`` (official NJGIN 21-county shoreline-clipped
  boundaries, keyed by 5-digit Census FIPS ``34001``-``34041``)

Outputs:
- ``data/processed/two_stage_counties.csv`` (21 counties with margins, swings,
  relative-to-state metrics, retention ratios, and county archetypes)
- ``data/processed/two_stage_archetypes.csv`` (vote-weighted aggregates for all 6 county
  archetypes plus ``Shore / exurban R (ex-Ocean)``)
- ``outputs/nj_counties.geojson`` (21-county GeoJSON joined with story metrics)
- ``docs/data/nj_counties.geojson`` (21-county GeoJSON loaded by the interactive map)
- ``docs/data/two_stage_data.json`` (compact JSON bundle for the GitHub Pages story)

Run: uv run python -m src.two_stage_story
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.counties import COUNTY_FIPS

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW_GEO = ROOT / "data" / "raw" / "geo"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
DOCS_DATA = ROOT / "docs" / "data"

COUNTY_MARGINS_CSV = PROCESSED / "county_margins.csv"
SEN_VS_HOUSE_CSV = PROCESSED / "sen26_vs_house26_county.csv"
RAW_NJ_COUNTIES_GEOJSON = RAW_GEO / "nj_counties_njgin.geojson"

OUT_COUNTIES_CSV = PROCESSED / "two_stage_counties.csv"
OUT_ARCHETYPES_CSV = PROCESSED / "two_stage_archetypes.csv"
OUT_GEOJSON = OUTPUTS / "nj_counties.geojson"
OUT_WEB_GEOJSON = DOCS_DATA / "nj_counties.geojson"
OUT_WEB_JSON = DOCS_DATA / "two_stage_data.json"

CONTEST_KEYS: tuple[str, ...] = (
    "gov17",
    "pres20",
    "sen20",
    "gov21",
    "pres24",
    "sen24",
    "gov25",
    "sen26",
)

CONTEST_META: tuple[dict[str, str], ...] = (
    {
        "key": "gov17",
        "year": "2017",
        "office": "Governor",
        "short": "2017 Gov",
        "matchup": "Murphy (D) v. Guadagno (R)",
        "status": "certified",
    },
    {
        "key": "pres20",
        "year": "2020",
        "office": "President",
        "short": "2020 Pres",
        "matchup": "Biden (D) v. Trump (R)",
        "status": "certified",
    },
    {
        "key": "sen20",
        "year": "2020",
        "office": "U.S. Senate",
        "short": "2020 Sen",
        "matchup": "Booker (D) v. Mehta (R)",
        "status": "certified",
    },
    {
        "key": "gov21",
        "year": "2021",
        "office": "Governor",
        "short": "2021 Gov",
        "matchup": "Murphy (D) v. Ciattarelli (R)",
        "status": "certified",
    },
    {
        "key": "pres24",
        "year": "2024",
        "office": "President",
        "short": "2024 Pres",
        "matchup": "Harris (D) v. Trump (R)",
        "status": "certified",
    },
    {
        "key": "sen24",
        "year": "2024",
        "office": "U.S. Senate",
        "short": "2024 Sen",
        "matchup": "Kim (D) v. Bashaw (R)",
        "status": "certified",
    },
    {
        "key": "gov25",
        "year": "2025",
        "office": "Governor",
        "short": "2025 Gov",
        "matchup": "Sherrill (D) v. Ciattarelli (R)",
        "status": "certified",
    },
    {
        "key": "sen26",
        "year": "2026",
        "office": "U.S. Senate",
        "short": "2026 Sen",
        "matchup": "Booker (D) v. Murphy (R)",
        "status": "county official (unofficial/county-certified)",
    },
)


@dataclass(frozen=True)
class ArchetypeDef:
    key: str
    label: str
    short_label: str
    color: str
    counties: tuple[str, ...]
    description: str


ARCHETYPES: tuple[ArchetypeDef, ...] = (
    ArchetypeDef(
        key="urban_core",
        label="Urban core",
        short_label="Urban core",
        color="#1d5fa7",
        counties=("ESSEX", "HUDSON", "UNION"),
        description="High-density NYC-adjacent cities; plunged in 2024, snapped back sharply in 2025, then added a modest Stage 2 gain.",
    ),
    ArchetypeDef(
        key="diverse_hubs",
        label="Diverse / immigrant hubs",
        short_label="Diverse hubs",
        color="#0f766e",
        counties=("PASSAIC", "MIDDLESEX", "CUMBERLAND"),
        description="Large Hispanic, Asian, and immigrant electorates; the epicenter of the 2024 Trump shift and the 2025 rubber-band snapback.",
    ),
    ArchetypeDef(
        key="affluent_suburbs",
        label="Affluent educated suburbs",
        short_label="Affluent suburbs",
        color="#5b2c91",
        counties=("BERGEN", "MORRIS", "SOMERSET", "HUNTERDON", "MERCER"),
        description="College-educated commuter suburbs (27.9% of NJ's vote); realigned steadily left since 2017 and broke new Democratic records in 2026.",
    ),
    ArchetypeDef(
        key="philly_suburbs",
        label="Philly suburbs",
        short_label="Philly suburbs",
        color="#2563eb",
        counties=("CAMDEN", "BURLINGTON", "GLOUCESTER"),
        description="Resisted the 2024 rightward shift better than any other bloc, then posted the largest non-Ocean Booker-vs.-Booker gain (+14.6 pts).",
    ),
    ArchetypeDef(
        key="shore_exurban_r",
        label="Shore / exurban R",
        short_label="Shore / exurban R",
        color="#b8322a",
        counties=("OCEAN", "MONMOUTH", "SUSSEX", "WARREN", "CAPE MAY"),
        description="Republican strongholds that barely budged in 2025 (+3.0 pts) before surging in 2026 (+18.7 pts overall, +13.6 pts ex-Ocean).",
    ),
    ArchetypeDef(
        key="south_swing",
        label="South Jersey swing / rural",
        short_label="South swing / rural",
        color="#c27803",
        counties=("ATLANTIC", "SALEM"),
        description="Working-class coastal and rural South Jersey; lagged 2017's coalition but delivered the steepest 2021-to-2025 Ciattarelli rebound.",
    ),
)

COUNTY_TO_ARCHETYPE: dict[str, ArchetypeDef] = {
    county: arch for arch in ARCHETYPES for county in arch.counties
}


def _margin(dem: float, rep: float, total: float) -> float:
    return float((dem - rep) / total * 100.0) if total > 0 else 0.0


def _linear_fit(xs: pd.Series[float], ys: pd.Series[float]) -> dict[str, float]:
    """Compute Pearson r, R^2, and OLS slope/intercept for two aligned series."""
    x_arr = xs.to_numpy(dtype=float)
    y_arr = ys.to_numpy(dtype=float)
    if len(x_arr) < 3:
        raise ValueError("Need at least 3 points for linear fit")
    r = float(np.corrcoef(x_arr, y_arr)[0, 1])
    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    return {
        "n": float(len(x_arr)),
        "r": round(r, 3),
        "r2": round(r * r, 3),
        "slope": round(float(slope), 4),
        "intercept": round(float(intercept), 3),
    }


def compute_statewide(cm: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Compute exact vote-weighted statewide totals and margins for all 8 contests."""
    out: dict[str, dict[str, float | int]] = {}
    for k in CONTEST_KEYS:
        d = int(cm[f"{k}_dem"].sum())
        r = int(cm[f"{k}_rep"].sum())
        t = int(cm[f"{k}_total"].sum())
        out[k] = {
            "dem": d,
            "rep": r,
            "other": t - d - r,
            "total": t,
            "margin": round(_margin(d, r, t), 2),
            "margin_exact": _margin(d, r, t),
        }
    return out


def build_county_table() -> tuple[pd.DataFrame, dict[str, dict[str, float | int]]]:
    """Load county_margins + sen26_vs_house26 and compute all Two-Stage Wave metrics."""
    if set(COUNTY_TO_ARCHETYPE) != set(COUNTY_FIPS):
        raise ValueError("Archetypes must partition all 21 NJ counties exactly")

    cm = pd.read_csv(COUNTY_MARGINS_CSV, dtype={"fips": str}).set_index("county")
    svh = pd.read_csv(SEN_VS_HOUSE_CSV).set_index("county")

    if set(cm.index) != set(COUNTY_FIPS):
        raise ValueError("county_margins.csv does not contain all 21 NJ counties")

    # Recompute exact margins from raw votes so downstream swings have zero rounding drift.
    df = cm.copy()
    for k in CONTEST_KEYS:
        df[f"{k}_margin"] = (df[f"{k}_dem"] - df[f"{k}_rep"]) / df[f"{k}_total"] * 100.0

    statewide = compute_statewide(df)

    df["archetype_key"] = [COUNTY_TO_ARCHETYPE[str(c)].key for c in df.index]
    df["archetype"] = [COUNTY_TO_ARCHETYPE[str(c)].label for c in df.index]

    # Core swings (positive = Democratic shift)
    df["swing_pres20_to_pres24"] = df["pres24_margin"] - df["pres20_margin"]
    df["swing_pres24_to_gov25"] = df["gov25_margin"] - df["pres24_margin"]
    df["swing_gov25_to_sen26"] = df["sen26_margin"] - df["gov25_margin"]
    df["swing_pres24_to_sen26"] = df["sen26_margin"] - df["pres24_margin"]
    df["swing_sen24_to_sen26"] = df["sen26_margin"] - df["sen24_margin"]
    df["swing_sen20_to_sen26"] = df["sen26_margin"] - df["sen20_margin"]
    df["swing_gov21_to_gov25"] = df["gov25_margin"] - df["gov21_margin"]
    df["swing_gov17_to_gov25"] = df["gov25_margin"] - df["gov17_margin"]

    # Relative-to-state margins (county_margin - statewide_margin)
    for k in CONTEST_KEYS:
        sw_m = float(statewide[k]["margin_exact"])
        df[f"{k}_vs_state"] = df[f"{k}_margin"] - sw_m

    # Relative-to-state swings (county_swing - statewide_swing)
    df["rel_swing_pres20_to_pres24"] = df["pres24_vs_state"] - df["pres20_vs_state"]
    df["rel_swing_pres24_to_gov25"] = df["gov25_vs_state"] - df["pres24_vs_state"]
    df["rel_swing_gov25_to_sen26"] = df["sen26_vs_state"] - df["gov25_vs_state"]
    df["rel_swing_pres24_to_sen26"] = df["sen26_vs_state"] - df["pres24_vs_state"]
    df["rel_swing_sen20_to_sen26"] = df["sen26_vs_state"] - df["sen20_vs_state"]
    df["rel_swing_gov21_to_gov25"] = df["gov25_vs_state"] - df["gov21_vs_state"]
    df["rel_swing_gov17_to_gov25"] = df["gov25_vs_state"] - df["gov17_vs_state"]

    # Vote share of 2026 statewide total & raw party retention ratios (%)
    total_sen26 = float(statewide["sen26"]["total"])
    df["sen26_vote_share_pct"] = df["sen26_total"] / total_sen26 * 100.0
    df["dem_ret_25_vs_24"] = df["gov25_dem"] / df["pres24_dem"] * 100.0
    df["rep_ret_25_vs_24"] = df["gov25_rep"] / df["pres24_rep"] * 100.0
    df["dem_ret_26_vs_25"] = df["sen26_dem"] / df["gov25_dem"] * 100.0
    df["rep_ret_26_vs_25"] = df["sen26_rep"] / df["gov25_rep"] * 100.0
    df["dem_ret_26_vs_24"] = df["sen26_dem"] / df["pres24_dem"] * 100.0
    df["rep_ret_26_vs_24"] = df["sen26_rep"] / df["pres24_rep"] * 100.0

    # Join 2026 House comparison columns
    df["cds"] = svh["cds"]
    df["has_uncontested_cd"] = svh["has_uncontested_cd"].astype(bool)
    df["house26_margin"] = svh["house26_margin"]
    df["sen_minus_house_margin"] = svh["sen_minus_house_margin"]
    df["swing_gov25_to_house26"] = svh["swing_gov25_to_house26"]

    return df.sort_values("fips"), statewide


def build_archetype_table(counties: pd.DataFrame) -> pd.DataFrame:
    """Aggregate exact vote-weighted margins and swings for all 6 county archetypes."""
    total_sen26 = float(counties["sen26_total"].sum())

    def _agg(
        key: str, label: str, short_label: str, color: str, names: tuple[str, ...]
    ) -> dict[str, object]:
        sub = counties.loc[list(names)]
        rec: dict[str, object] = {
            "archetype_key": key,
            "archetype": label,
            "short_label": short_label,
            "color": color,
            "n_counties": len(names),
            "counties": ", ".join(c.title() for c in names),
            "sen26_vote_share_pct": float(sub["sen26_total"].sum())
            / total_sen26
            * 100.0,
        }
        margins: dict[str, float] = {}
        for k in CONTEST_KEYS:
            d = int(sub[f"{k}_dem"].sum())
            r = int(sub[f"{k}_rep"].sum())
            t = int(sub[f"{k}_total"].sum())
            m = _margin(d, r, t)
            margins[k] = m
            rec[f"{k}_dem"] = d
            rec[f"{k}_rep"] = r
            rec[f"{k}_total"] = t
            rec[f"{k}_margin"] = m
        rec["swing_pres20_to_pres24"] = margins["pres24"] - margins["pres20"]
        rec["swing_pres24_to_gov25"] = margins["gov25"] - margins["pres24"]
        rec["swing_gov25_to_sen26"] = margins["sen26"] - margins["gov25"]
        rec["swing_pres24_to_sen26"] = margins["sen26"] - margins["pres24"]
        rec["swing_sen20_to_sen26"] = margins["sen26"] - margins["sen20"]
        rec["swing_gov21_to_gov25"] = margins["gov25"] - margins["gov21"]
        rec["swing_gov17_to_gov25"] = margins["gov25"] - margins["gov17"]
        return rec

    rows: list[dict[str, object]] = [
        _agg(a.key, a.label, a.short_label, a.color, a.counties) for a in ARCHETYPES
    ]
    # Add Shore / exurban R excluding Ocean so readers can isolate Lakewood's Vaad effect.
    shore = next(a for a in ARCHETYPES if a.key == "shore_exurban_r")
    shore_ex_ocean = tuple(c for c in shore.counties if c != "OCEAN")
    rows.append(
        _agg(
            "shore_exurban_r_ex_ocean",
            "Shore / exurban R (ex-Ocean)",
            "Shore (ex-Ocean)",
            "#d9534f",
            shore_ex_ocean,
        )
    )
    return pd.DataFrame(rows)


def build_county_geojson(counties: pd.DataFrame) -> dict[str, Any]:
    """Join official NJGIN 21-county polygons with compact Two-Stage Wave properties."""
    raw: dict[str, Any] = json.loads(
        RAW_NJ_COUNTIES_GEOJSON.read_text(encoding="utf-8")
    )
    by_fips: dict[str, dict[str, Any]] = {
        str(fips): {str(k): v for k, v in row.items()}
        for fips, row in counties.set_index("fips").to_dict(orient="index").items()
    }

    features: list[dict[str, Any]] = []
    seen_fips: set[str] = set()
    for feat in raw["features"]:
        fips = str(feat["properties"]["FIPSSTCO"])
        if fips not in by_fips:
            raise ValueError(f"Unexpected county FIPS {fips!r} in NJGIN GeoJSON")
        seen_fips.add(fips)
        r = by_fips[fips]
        cname = str(feat["properties"]["COUNTY"]).title()
        features.append(
            {
                "type": "Feature",
                "geometry": feat["geometry"],
                "properties": {
                    "fips": fips,
                    "county": cname,
                    "arch_key": str(r["archetype_key"]),
                    "arch": str(r["archetype"]),
                    "gov17": round(float(r["gov17_margin"]), 2),
                    "pres20": round(float(r["pres20_margin"]), 2),
                    "sen20": round(float(r["sen20_margin"]), 2),
                    "gov21": round(float(r["gov21_margin"]), 2),
                    "pres24": round(float(r["pres24_margin"]), 2),
                    "sen24": round(float(r["sen24_margin"]), 2),
                    "gov25": round(float(r["gov25_margin"]), 2),
                    "sen26": round(float(r["sen26_margin"]), 2),
                    "house26": round(float(r["house26_margin"]), 2),
                    "sw20_24": round(float(r["swing_pres20_to_pres24"]), 2),
                    "sw24_25": round(float(r["swing_pres24_to_gov25"]), 2),
                    "sw25_26": round(float(r["swing_gov25_to_sen26"]), 2),
                    "sw24_26": round(float(r["swing_pres24_to_sen26"]), 2),
                    "sw_s20_26": round(float(r["swing_sen20_to_sen26"]), 2),
                    "sw_g21_25": round(float(r["swing_gov21_to_gov25"]), 2),
                    "sw_g17_25": round(float(r["swing_gov17_to_gov25"]), 2),
                    "rel_g17_25": round(float(r["rel_swing_gov17_to_gov25"]), 2),
                    "rel_s20_26": round(float(r["rel_swing_sen20_to_sen26"]), 2),
                    "rel_24_25": round(float(r["rel_swing_pres24_to_gov25"]), 2),
                    "rel_25_26": round(float(r["rel_swing_gov25_to_sen26"]), 2),
                    "sen_gap": None
                    if pd.isna(r["sen_minus_house_margin"])
                    else round(float(r["sen_minus_house_margin"]), 2),
                    "tot26": int(r["sen26_total"]),
                },
            }
        )

    if seen_fips != set(COUNTY_FIPS.values()):
        raise ValueError(
            f"GeoJSON FIPS mismatch: missing={sorted(set(COUNTY_FIPS.values()) - seen_fips)}"
        )

    features.sort(key=lambda f: str(f["properties"]["fips"]))
    return {"type": "FeatureCollection", "features": features}


def build_web_bundle(
    counties: pd.DataFrame,
    archetypes: pd.DataFrame,
    statewide: dict[str, dict[str, float | int]],
) -> dict[str, Any]:
    """Assemble compact JSON bundle for the Two-Stage Wave interactive story."""
    sw_clean: dict[str, dict[str, float | int]] = {}
    for k in CONTEST_KEYS:
        item = statewide[k]
        sw_clean[k] = {
            "dem": int(item["dem"]),
            "rep": int(item["rep"]),
            "other": int(item["other"]),
            "total": int(item["total"]),
            "margin": round(float(item["margin_exact"]), 2),
        }

    sw_swings = {
        "pres20_to_pres24": round(
            float(statewide["pres24"]["margin_exact"])
            - float(statewide["pres20"]["margin_exact"]),
            2,
        ),
        "pres24_to_gov25": round(
            float(statewide["gov25"]["margin_exact"])
            - float(statewide["pres24"]["margin_exact"]),
            2,
        ),
        "gov25_to_sen26": round(
            float(statewide["sen26"]["margin_exact"])
            - float(statewide["gov25"]["margin_exact"]),
            2,
        ),
        "pres24_to_sen26": round(
            float(statewide["sen26"]["margin_exact"])
            - float(statewide["pres24"]["margin_exact"]),
            2,
        ),
        "sen24_to_sen26": round(
            float(statewide["sen26"]["margin_exact"])
            - float(statewide["sen24"]["margin_exact"]),
            2,
        ),
        "sen20_to_sen26": round(
            float(statewide["sen26"]["margin_exact"])
            - float(statewide["sen20"]["margin_exact"]),
            2,
        ),
        "gov21_to_gov25": round(
            float(statewide["gov25"]["margin_exact"])
            - float(statewide["gov21"]["margin_exact"]),
            2,
        ),
        "gov17_to_gov25": round(
            float(statewide["gov25"]["margin_exact"])
            - float(statewide["gov17"]["margin_exact"]),
            2,
        ),
    }

    sw_retention = {
        "dem_25_vs_24": round(
            int(statewide["gov25"]["dem"]) / int(statewide["pres24"]["dem"]) * 100.0, 1
        ),
        "rep_25_vs_24": round(
            int(statewide["gov25"]["rep"]) / int(statewide["pres24"]["rep"]) * 100.0, 1
        ),
        "dem_26_vs_25": round(
            int(statewide["sen26"]["dem"]) / int(statewide["gov25"]["dem"]) * 100.0, 1
        ),
        "rep_26_vs_25": round(
            int(statewide["sen26"]["rep"]) / int(statewide["gov25"]["rep"]) * 100.0, 1
        ),
        "dem_26_vs_24": round(
            int(statewide["sen26"]["dem"]) / int(statewide["pres24"]["dem"]) * 100.0, 1
        ),
        "rep_26_vs_24": round(
            int(statewide["sen26"]["rep"]) / int(statewide["pres24"]["rep"]) * 100.0, 1
        ),
    }

    ex_ocean = counties.drop(index="OCEAN")
    contested_house = counties.dropna(subset=["swing_gov25_to_house26"])

    correlations = {
        "stage1_vs_2024": _linear_fit(
            counties["swing_pres20_to_pres24"], counties["swing_pres24_to_gov25"]
        ),
        "stage2_vs_2024": _linear_fit(
            counties["swing_pres20_to_pres24"], counties["swing_gov25_to_sen26"]
        ),
        "stage2_vs_2024_ex_ocean": _linear_fit(
            ex_ocean["swing_pres20_to_pres24"], ex_ocean["swing_gov25_to_sen26"]
        ),
        "stage2_house_vs_2024": _linear_fit(
            contested_house["swing_pres20_to_pres24"],
            contested_house["swing_gov25_to_house26"],
        ),
        "total_vs_2024": _linear_fit(
            counties["swing_pres20_to_pres24"], counties["swing_pres24_to_sen26"]
        ),
        "stage1_vs_stage2": _linear_fit(
            counties["swing_pres24_to_gov25"], counties["swing_gov25_to_sen26"]
        ),
        "stage1_vs_stage2_ex_ocean": _linear_fit(
            ex_ocean["swing_pres24_to_gov25"], ex_ocean["swing_gov25_to_sen26"]
        ),
        "gov17_vs_gov25_rel": _linear_fit(
            counties["gov17_vs_state"], counties["gov25_vs_state"]
        ),
    }

    counties_payload: list[dict[str, Any]] = []
    for county_upper, r in counties.iterrows():
        arch_def = COUNTY_TO_ARCHETYPE[str(county_upper)]
        counties_payload.append(
            {
                "county": str(county_upper).title(),
                "fips": str(r["fips"]),
                "arch_key": arch_def.key,
                "arch": arch_def.label,
                "arch_short": arch_def.short_label,
                "arch_color": arch_def.color,
                "cds": str(r["cds"]),
                "uncontested_cd": bool(r["has_uncontested_cd"]),
                "gov17": round(float(r["gov17_margin"]), 2),
                "pres20": round(float(r["pres20_margin"]), 2),
                "sen20": round(float(r["sen20_margin"]), 2),
                "gov21": round(float(r["gov21_margin"]), 2),
                "pres24": round(float(r["pres24_margin"]), 2),
                "sen24": round(float(r["sen24_margin"]), 2),
                "gov25": round(float(r["gov25_margin"]), 2),
                "sen26": round(float(r["sen26_margin"]), 2),
                "house26": round(float(r["house26_margin"]), 2),
                "gov17_vs_state": round(float(r["gov17_vs_state"]), 2),
                "pres20_vs_state": round(float(r["pres20_vs_state"]), 2),
                "sen20_vs_state": round(float(r["sen20_vs_state"]), 2),
                "gov21_vs_state": round(float(r["gov21_vs_state"]), 2),
                "pres24_vs_state": round(float(r["pres24_vs_state"]), 2),
                "sen24_vs_state": round(float(r["sen24_vs_state"]), 2),
                "gov25_vs_state": round(float(r["gov25_vs_state"]), 2),
                "sen26_vs_state": round(float(r["sen26_vs_state"]), 2),
                "sw20_24": round(float(r["swing_pres20_to_pres24"]), 2),
                "sw24_25": round(float(r["swing_pres24_to_gov25"]), 2),
                "sw25_26": round(float(r["swing_gov25_to_sen26"]), 2),
                "sw24_26": round(float(r["swing_pres24_to_sen26"]), 2),
                "sw_s24_26": round(float(r["swing_sen24_to_sen26"]), 2),
                "sw_s20_26": round(float(r["swing_sen20_to_sen26"]), 2),
                "sw_g21_25": round(float(r["swing_gov21_to_gov25"]), 2),
                "sw_g17_25": round(float(r["swing_gov17_to_gov25"]), 2),
                "sw25_h26": None
                if pd.isna(r["swing_gov25_to_house26"])
                else round(float(r["swing_gov25_to_house26"]), 2),
                "sen_gap": None
                if pd.isna(r["sen_minus_house_margin"])
                else round(float(r["sen_minus_house_margin"]), 2),
                "rel_24_25": round(float(r["rel_swing_pres24_to_gov25"]), 2),
                "rel_25_26": round(float(r["rel_swing_gov25_to_sen26"]), 2),
                "rel_s20_26": round(float(r["rel_swing_sen20_to_sen26"]), 2),
                "rel_g21_25": round(float(r["rel_swing_gov21_to_gov25"]), 2),
                "rel_g17_25": round(float(r["rel_swing_gov17_to_gov25"]), 2),
                "pres24_dem": int(r["pres24_dem"]),
                "pres24_rep": int(r["pres24_rep"]),
                "pres24_total": int(r["pres24_total"]),
                "gov25_dem": int(r["gov25_dem"]),
                "gov25_rep": int(r["gov25_rep"]),
                "gov25_total": int(r["gov25_total"]),
                "sen26_dem": int(r["sen26_dem"]),
                "sen26_rep": int(r["sen26_rep"]),
                "sen26_total": int(r["sen26_total"]),
                "sen20_dem": int(r["sen20_dem"]),
                "sen20_rep": int(r["sen20_rep"]),
                "sen20_total": int(r["sen20_total"]),
                "gov21_dem": int(r["gov21_dem"]),
                "gov21_rep": int(r["gov21_rep"]),
                "gov21_total": int(r["gov21_total"]),
                "gov17_dem": int(r["gov17_dem"]),
                "gov17_rep": int(r["gov17_rep"]),
                "gov17_total": int(r["gov17_total"]),
                "share26": round(float(r["sen26_vote_share_pct"]), 1),
                "dem_ret_26_25": round(float(r["dem_ret_26_vs_25"]), 1),
                "rep_ret_26_25": round(float(r["rep_ret_26_vs_25"]), 1),
                "dem_ret_26_24": round(float(r["dem_ret_26_vs_24"]), 1),
                "rep_ret_26_24": round(float(r["rep_ret_26_vs_24"]), 1),
            }
        )

    desc_by_key = {a.key: a.description for a in ARCHETYPES}
    desc_by_key["shore_exurban_r_ex_ocean"] = (
        "Shore / exurban Republican counties excluding Ocean's Lakewood Vaad Senate split."
    )

    archetypes_payload: list[dict[str, Any]] = []
    for _, r in archetypes.iterrows():
        key = str(r["archetype_key"])
        archetypes_payload.append(
            {
                "key": key,
                "label": str(r["archetype"]),
                "short_label": str(r["short_label"]),
                "color": str(r["color"]),
                "n_counties": int(r["n_counties"]),
                "counties": str(r["counties"]),
                "description": desc_by_key[key],
                "share26": round(float(r["sen26_vote_share_pct"]), 1),
                "gov17": round(float(r["gov17_margin"]), 2),
                "pres20": round(float(r["pres20_margin"]), 2),
                "sen20": round(float(r["sen20_margin"]), 2),
                "gov21": round(float(r["gov21_margin"]), 2),
                "pres24": round(float(r["pres24_margin"]), 2),
                "sen24": round(float(r["sen24_margin"]), 2),
                "gov25": round(float(r["gov25_margin"]), 2),
                "sen26": round(float(r["sen26_margin"]), 2),
                "sw20_24": round(float(r["swing_pres20_to_pres24"]), 2),
                "sw24_25": round(float(r["swing_pres24_to_gov25"]), 2),
                "sw25_26": round(float(r["swing_gov25_to_sen26"]), 2),
                "sw24_26": round(float(r["swing_pres24_to_sen26"]), 2),
                "sw_s20_26": round(float(r["swing_sen20_to_sen26"]), 2),
                "sw_g21_25": round(float(r["swing_gov21_to_gov25"]), 2),
                "sw_g17_25": round(float(r["swing_gov17_to_gov25"]), 2),
                "sen26_total": int(r["sen26_total"]),
            }
        )

    return {
        "contests": list(CONTEST_META),
        "statewide": sw_clean,
        "statewide_swings": sw_swings,
        "statewide_retention": sw_retention,
        "correlations": correlations,
        "archetypes": archetypes_payload,
        "counties": counties_payload,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    counties, statewide = build_county_table()
    archetypes = build_archetype_table(counties)
    geojson = build_county_geojson(counties)
    bundle = build_web_bundle(counties, archetypes, statewide)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    DOCS_DATA.mkdir(parents=True, exist_ok=True)

    counties.to_csv(OUT_COUNTIES_CSV, float_format="%.2f")
    archetypes.to_csv(OUT_ARCHETYPES_CSV, index=False, float_format="%.2f")

    geojson_text = json.dumps(geojson, separators=(",", ":"))
    OUT_GEOJSON.write_text(geojson_text, encoding="utf-8")
    OUT_WEB_GEOJSON.write_text(geojson_text, encoding="utf-8")
    OUT_WEB_JSON.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    logger.info("wrote %s (%d rows)", OUT_COUNTIES_CSV, len(counties))
    logger.info("wrote %s (%d rows)", OUT_ARCHETYPES_CSV, len(archetypes))
    logger.info(
        "wrote %s (%d features, %d KB)",
        OUT_GEOJSON,
        len(geojson["features"]),
        OUT_GEOJSON.stat().st_size // 1024,
    )
    logger.info("wrote %s (%d KB)", OUT_WEB_JSON, OUT_WEB_JSON.stat().st_size // 1024)
    c = bundle["correlations"]
    logger.info(
        "Correlations: Stage1(24->25) vs 20->24 r=%+.3f | Stage2(25->26) r=%+.3f (ex-Ocean %+.3f) | Stage1 vs Stage2 r=%+.3f",
        c["stage1_vs_2024"]["r"],
        c["stage2_vs_2024"]["r"],
        c["stage2_vs_2024_ex_ocean"]["r"],
        c["stage1_vs_stage2"]["r"],
    )


if __name__ == "__main__":
    main()
