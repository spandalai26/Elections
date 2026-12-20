"""Build the 2026 U.S. Senate vs. U.S. House comparison tables across all 21 NJ counties.

Reads official county results extracted by ``src.county_2026`` and baseline
margins from ``src.build_county_table``, filters uncontested NJ-08 (no
Republican nominee) from contested House margin aggregates, and writes:
- ``data/processed/sen26_vs_house26_county.csv`` (21 counties, FIPS-sorted)
- ``data/processed/house26_district_totals.csv`` (12 congressional districts)
- ``outputs/sen26_vs_house26_county.md`` (formatted comparison tables)

Run: uv run python -m src.build_senate_vs_house
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.counties import COUNTY_FIPS
from src.county_2026 import HOUSE_DISTRICTS_2026
from src.parse_state_pdf import parse_contest_pdf, parse_house_pdf

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

OFFICIAL_SENATE_2026 = RAW / "2026" / "2026-official-general-results-us-senate.pdf"
OFFICIAL_HOUSE_2026 = RAW / "2026" / "2026-official-general-results-us-house.pdf"
SENATE_CSV = PROCESSED / "sen26_county_official.csv"
HOUSE_CD_CSV = PROCESSED / "house26_county_district.csv"
MARGINS_CSV = PROCESSED / "county_margins.csv"

OUT_COUNTY_CSV = PROCESSED / "sen26_vs_house26_county.csv"
OUT_DISTRICT_CSV = PROCESSED / "house26_district_totals.csv"
OUT_MARKDOWN = OUTPUTS / "sen26_vs_house26_county.md"


def load_senate26() -> tuple[pd.DataFrame, bool]:
    """Load 2026 county Senate totals, preferring certified NJ DOS statewide PDF."""
    if OFFICIAL_SENATE_2026.exists():
        res = parse_contest_pdf(OFFICIAL_SENATE_2026)
        rows: dict[str, dict[str, int]] = {
            c: {"dem": 0, "rep": 0, "total": 0} for c in COUNTY_FIPS
        }
        for cand in res.candidates:
            for county, votes in cand.county_votes.items():
                rows[county]["total"] += votes
                if cand.party == "DEM":
                    rows[county]["dem"] += votes
                elif cand.party == "REP":
                    rows[county]["rep"] += votes
        out_rows = [
            {
                "county": county,
                "dem": vals["dem"],
                "rep": vals["rep"],
                "total": vals["total"],
                "margin": (vals["dem"] - vals["rep"]) / vals["total"] * 100.0,
                "source": OFFICIAL_SENATE_2026.name,
            }
            for county, vals in rows.items()
        ]
        return pd.DataFrame(out_rows), True
    return pd.read_csv(SENATE_CSV), False


def load_house26_county_district() -> tuple[pd.DataFrame, bool]:
    """Load 2026 county-by-CD House totals, preferring certified NJ DOS statewide PDF."""
    if OFFICIAL_HOUSE_2026.exists():
        parsed = parse_house_pdf(OFFICIAL_HOUSE_2026)
        out_rows: list[dict[str, object]] = []
        for cd, spec in sorted(HOUSE_DISTRICTS_2026.items()):
            dist = parsed[cd]
            if set(dist.county_votes) != set(spec.counties):
                raise ValueError(
                    f"{OFFICIAL_HOUSE_2026.name} {cd}: counties "
                    f"{sorted(dist.county_votes)} != expected {sorted(spec.counties)}"
                )
            for county in spec.counties:
                dem, rep, total = dist.county_votes[county]
                margin = (dem - rep) / total * 100.0 if spec.contested else np.nan
                out_rows.append(
                    {
                        "county": county,
                        "fips": COUNTY_FIPS[county],
                        "cd": cd,
                        "contested": spec.contested,
                        "dem": dem,
                        "rep": rep,
                        "total": total,
                        "margin": margin,
                        "source": OFFICIAL_HOUSE_2026.name,
                    }
                )
        return pd.DataFrame(out_rows).sort_values(["fips", "cd"]).reset_index(
            drop=True
        ), True
    return pd.read_csv(HOUSE_CD_CSV), False


def build_district_totals(house_cd: pd.DataFrame) -> pd.DataFrame:
    """Aggregate county-district House results to the 12 congressional districts."""
    rows: list[dict[str, object]] = []
    for cd, spec in sorted(HOUSE_DISTRICTS_2026.items()):
        sub = house_cd[house_cd["cd"] == cd]
        if set(sub["county"]) != set(spec.counties):
            raise ValueError(
                f"{cd}: counties {sorted(sub['county'])} != expected {sorted(spec.counties)}"
            )
        dem = int(sub["dem"].sum())
        rep = int(sub["rep"].sum())
        total = int(sub["total"].sum())
        margin = (dem - rep) / total * 100 if spec.contested else np.nan
        rows.append(
            {
                "cd": cd,
                "contested": spec.contested,
                "counties": ", ".join(c.title() for c in spec.counties),
                "dem": dem,
                "rep": rep,
                "total": total,
                "margin": margin,
                "dem_share_pct": dem / total * 100,
            }
        )
    return pd.DataFrame(rows).set_index("cd")


def _as_int(val: Any) -> int:
    return int(val)


def _as_float(val: Any) -> float:
    return float(val)


def build_county_comparison(
    senate: pd.DataFrame,
    house_cd: pd.DataFrame,
    margins: pd.DataFrame,
) -> pd.DataFrame:
    """Build the 21-county 2026 Senate-vs-House comparison table.

    NJ-08 had no Republican nominee in 2026 and affects parts of Essex, Hudson,
    and Union counties. Contested House totals exclude NJ-08; for those three
    counties, countywide Senate and contested-only House cover different
    geographic footprints, so ``sen_minus_house_*`` and ``swing_gov25_to_house26``
    are left as NaN/NA rather than mixing footprints.
    """
    sen = senate.set_index("county")
    base = margins.set_index("county")
    if set(sen.index) != set(COUNTY_FIPS):
        raise ValueError("2026 Senate county table is incomplete")
    if set(house_cd["county"]) != set(COUNTY_FIPS):
        raise ValueError("2026 House county-district table is incomplete")

    records: list[dict[str, object]] = []
    for county, fips in COUNTY_FIPS.items():
        s = sen.loc[county]
        h_all = house_cd[house_cd["county"] == county].sort_values("cd")
        h_cont = h_all[h_all["contested"]]
        h_uncont = h_all[~h_all["contested"]]

        has_uncont = not h_uncont.empty
        all_total = int(h_all["total"].sum())
        uncont_total = int(h_uncont["total"].sum())
        uncont_share = uncont_total / all_total * 100 if all_total else 0.0

        sen_dem = _as_int(s["dem"])
        sen_rep = _as_int(s["rep"])
        sen_total = _as_int(s["total"])
        sen_margin = (sen_dem - sen_rep) / sen_total * 100

        h_dem = int(h_cont["dem"].sum())
        h_rep = int(h_cont["rep"].sum())
        h_total = int(h_cont["total"].sum())
        h_margin = (h_dem - h_rep) / h_total * 100

        gov25_dem = _as_int(base.loc[county, "gov25_dem"])
        gov25_rep = _as_int(base.loc[county, "gov25_rep"])
        gov25_total = _as_int(base.loc[county, "gov25_total"])
        gov25_margin = (gov25_dem - gov25_rep) / gov25_total * 100
        pres24_margin = (
            (
                _as_int(base.loc[county, "pres24_dem"])
                - _as_int(base.loc[county, "pres24_rep"])
            )
            / _as_int(base.loc[county, "pres24_total"])
            * 100
        )
        sen20_margin = (
            (
                _as_int(base.loc[county, "sen20_dem"])
                - _as_int(base.loc[county, "sen20_rep"])
            )
            / _as_int(base.loc[county, "sen20_total"])
            * 100
        )

        records.append(
            {
                "county": county,
                "fips": fips,
                "cds": ", ".join(h_all["cd"].tolist()),
                "has_uncontested_cd": has_uncont,
                "uncontested_house_share_pct": uncont_share,
                "sen26_dem": sen_dem,
                "sen26_rep": sen_rep,
                "sen26_total": sen_total,
                "sen26_margin": sen_margin,
                "house26_dem": h_dem,
                "house26_rep": h_rep,
                "house26_total": h_total,
                "house26_margin": h_margin,
                "house26_all_total": all_total,
                "sen_minus_house_margin": np.nan
                if has_uncont
                else sen_margin - h_margin,
                "sen_minus_house_dem": pd.NA if has_uncont else sen_dem - h_dem,
                "sen_minus_house_rep": pd.NA if has_uncont else sen_rep - h_rep,
                "house_minus_sen_total": all_total - sen_total,
                "gov25_dem": gov25_dem,
                "gov25_rep": gov25_rep,
                "gov25_total": gov25_total,
                "gov25_margin": gov25_margin,
                "pres24_margin": pres24_margin,
                "sen20_margin": sen20_margin,
                "swing_gov25_to_sen26": sen_margin - gov25_margin,
                "swing_gov25_to_house26": (
                    np.nan if has_uncont else h_margin - gov25_margin
                ),
            }
        )

    df = pd.DataFrame(records).set_index("county").sort_values("fips")
    df["sen_minus_house_dem"] = df["sen_minus_house_dem"].astype("Int64")
    df["sen_minus_house_rep"] = df["sen_minus_house_rep"].astype("Int64")
    return df


def _fmt_margin(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "—"
    prefix = "D+" if val >= 0 else "R+"
    return f"{prefix}{abs(val):.2f}"


def _fmt_pts(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val:+.2f}"


def _fmt_signed_int(val: Any) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{int(val):+,d}"


def render_markdown(county_df: pd.DataFrame, district_df: pd.DataFrame) -> str:
    """Format the 21-county comparison and 12-district summary as Markdown."""
    contested = county_df[~county_df["has_uncontested_cd"]].sort_values(
        "sen_minus_house_margin", ascending=False
    )
    partial = county_df[county_df["has_uncontested_cd"]].sort_values("fips")

    # Summary aggregates
    c18_gov_m = float(
        (contested["gov25_dem"].sum() - contested["gov25_rep"].sum())
        / contested["gov25_total"].sum()
        * 100
    )
    c18_sen_m = float(
        (contested["sen26_dem"].sum() - contested["sen26_rep"].sum())
        / contested["sen26_total"].sum()
        * 100
    )
    c18_hse_m = float(
        (contested["house26_dem"].sum() - contested["house26_rep"].sum())
        / contested["house26_total"].sum()
        * 100
    )
    c18_d_diff = int(contested["sen26_dem"].sum() - contested["house26_dem"].sum())
    c18_r_diff = int(contested["sen26_rep"].sum() - contested["house26_rep"].sum())

    all_gov_m = float(
        (county_df["gov25_dem"].sum() - county_df["gov25_rep"].sum())
        / county_df["gov25_total"].sum()
        * 100
    )
    all_sen_m = float(
        (county_df["sen26_dem"].sum() - county_df["sen26_rep"].sum())
        / county_df["sen26_total"].sum()
        * 100
    )
    all_hse_m = float(
        (county_df["house26_dem"].sum() - county_df["house26_rep"].sum())
        / county_df["house26_total"].sum()
        * 100
    )

    is_certified = OFFICIAL_SENATE_2026.exists() and OFFICIAL_HOUSE_2026.exists()
    source_line = (
        "Source: Certified New Jersey Division of Elections statewide results "
        "(Board of State Canvassers; ballot candidates, excluding scatter write-ins). "
        if is_certified
        else (
            "Source: Official county clerk / board of elections results "
            "(unofficial/county-certified; NJ Division of Elections statewide "
            "certification pending). "
        )
    )
    lines = [
        "# 2026 New Jersey U.S. Senate vs. U.S. House Comparison (All 21 Counties)",
        "",
        (
            source_line + "Margins are `(Dem − Rep) / Total Votes` "
            "(percentage points, positive = Democratic). Positive `Sen − House` "
            "means Cory Booker ran ahead of Democratic U.S. House nominees in the county."
        ),
        "",
        "## County Comparison Table",
        "",
        (
            "The 18 fully contested counties are sorted by `Sen − House` descending. "
            "Essex, Hudson, and Union include uncontested **NJ-08** (no Republican "
            "nominee), so their contested House margins exclude NJ-08 and their "
            "`Sen − House` deltas are omitted to avoid comparing countywide Senate "
            "against partial-county House."
        ),
        "",
        "| County | CDs | 2025 Gov | 2026 Senate | 2026 House (Cont.) | Sen − House | Booker D Surplus | Murphy R Diff | 25→26 Sen | 25→26 House | Roll-Off (H−S) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for county, r in contested.iterrows():
        label = (
            f"**{str(county).title()}**" if county == "OCEAN" else str(county).title()
        )
        lines.append(
            f"| {label} | {r['cds']} | {_fmt_margin(r['gov25_margin'])} | "
            f"{_fmt_margin(r['sen26_margin'])} | {_fmt_margin(r['house26_margin'])} | "
            f"{_fmt_pts(r['sen_minus_house_margin'])} | "
            f"{_fmt_signed_int(r['sen_minus_house_dem'])} | "
            f"{_fmt_signed_int(r['sen_minus_house_rep'])} | "
            f"{_fmt_pts(r['swing_gov25_to_sen26'])} | "
            f"{_fmt_pts(r['swing_gov25_to_house26'])} | "
            f"{int(r['house_minus_sen_total']):+,d} |"
        )

    lines.append(
        f"| **18 Contested Counties Total** | 11 CDs | **{_fmt_margin(c18_gov_m)}** | "
        f"**{_fmt_margin(c18_sen_m)}** | **{_fmt_margin(c18_hse_m)}** | "
        f"**{_fmt_pts(c18_sen_m - c18_hse_m)}** | "
        f"**{c18_d_diff:+,d}** | **{c18_r_diff:+,d}** | "
        f"**{_fmt_pts(c18_sen_m - c18_gov_m)}** | **{_fmt_pts(c18_hse_m - c18_gov_m)}** | "
        f"**{int(contested['house_minus_sen_total'].sum()):+,d}** |"
    )

    for county, r in partial.iterrows():
        cds_marked = str(r["cds"]).replace("NJ-08", "NJ-08*")
        note = f" ({r['uncontested_house_share_pct']:.1f}% NJ-08)"
        lines.append(
            f"| {str(county).title()}* | {cds_marked}{note} | {_fmt_margin(r['gov25_margin'])} | "
            f"{_fmt_margin(r['sen26_margin'])} | {_fmt_margin(r['house26_margin'])} | "
            f"— | — | — | {_fmt_pts(r['swing_gov25_to_sen26'])} | — | "
            f"{int(r['house_minus_sen_total']):+,d} |"
        )

    lines.append(
        f"| **All 21 Counties Total** | 12 CDs (11 cont.) | **{_fmt_margin(all_gov_m)}** | "
        f"**{_fmt_margin(all_sen_m)}** | **{_fmt_margin(all_hse_m)}** | "
        f"— | — | — | **{_fmt_pts(all_sen_m - all_gov_m)}** | — | "
        f"**{int(county_df['house_minus_sen_total'].sum()):+,d}** |"
    )

    essex_share = _as_float(partial.loc["ESSEX", "uncontested_house_share_pct"])
    hudson_share = _as_float(partial.loc["HUDSON", "uncontested_house_share_pct"])
    union_share = _as_float(partial.loc["UNION", "uncontested_house_share_pct"])
    lines.extend(
        [
            "",
            (
                "> `*` **NJ-08 uncontested caveat (Essex, Hudson, Union):** NJ-08 had no "
                "Republican nominee (Rob Menendez vs. three minor-party/independent "
                f"candidates) and accounted for {essex_share:.1f}% of House votes in Essex, "
                f"{hudson_share:.1f}% in Hudson, and {union_share:.1f}% in Union. "
                "Contested House margins above exclude NJ-08. "
                "In Union County, where district-level Senate returns are available in "
                "`union.pdf`, an exact like-for-like comparison across the 376 "
                "contested-CD precincts (NJ-07, NJ-10, NJ-12) yields Senate `D+44.05` "
                "vs. House `D+44.04` (`+0.01` pts)."
            ),
            "",
            "## 2026 U.S. House District Totals (NJ-01 through NJ-12)",
            "",
            "| District | Counties | Contested | Dem Votes | Rep Votes | Total Votes | Margin |",
            "| --- | --- | :---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for cd, r in district_df.iterrows():
        status = "Yes" if r["contested"] else "No (no R)"
        margin = (
            _fmt_margin(r["margin"])
            if r["contested"]
            else f"D {r['dem_share_pct']:.1f}%"
        )
        lines.append(
            f"| {cd} | {r['counties']} | {status} | "
            f"{int(r['dem']):,d} | {int(r['rep']):,d} | {int(r['total']):,d} | {margin} |"
        )

    return "\n".join(lines) + "\n"


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    senate, sen_cert = load_senate26()
    house_cd, house_cert = load_house26_county_district()
    logger.info(
        "loaded 2026 Senate (%s) and House (%s)",
        "certified NJ DOS" if sen_cert else "county official",
        "certified NJ DOS" if house_cert else "county official",
    )
    margins = pd.read_csv(MARGINS_CSV)
    district_df = build_district_totals(house_cd)
    county_df = build_county_comparison(senate, house_cd, margins)
    return county_df, district_df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    county_df, district_df = build()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    county_df.to_csv(OUT_COUNTY_CSV, float_format="%.2f")
    district_df.to_csv(OUT_DISTRICT_CSV, float_format="%.2f")
    OUT_MARKDOWN.write_text(render_markdown(county_df, district_df), encoding="utf-8")
    logger.info("wrote %s (%d counties)", OUT_COUNTY_CSV, len(county_df))
    logger.info("wrote %s (%d districts)", OUT_DISTRICT_CSV, len(district_df))
    logger.info("wrote %s", OUT_MARKDOWN)


if __name__ == "__main__":
    main()
