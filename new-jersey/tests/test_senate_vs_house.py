"""Parser and reconciliation tests for 2026 U.S. House and Senate-vs-House tables."""

from __future__ import annotations

import pandas as pd
import pytest

from src.build_senate_vs_house import (
    HOUSE_CD_CSV,
    OUT_COUNTY_CSV,
    OUT_DISTRICT_CSV,
    build,
    render_markdown,
)
from src.clarity import CLARITY_2026
from src.counties import COUNTY_FIPS
from src.county_2026 import (
    COUNTY_CDS_2026,
    HOUSE_DISTRICTS_2026,
    PDF_DIR,
    SUMMARY_PDFS,
    bergen_house,
    clarity_house,
    summary_pdf_house,
    warren_house,
)


@pytest.fixture(scope="module")
def built_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    return build()


@pytest.mark.parametrize("county", sorted(CLARITY_2026))
def test_clarity_house_parses_all_counties(county: str) -> None:
    rows = clarity_house(county)
    assert tuple(r.cd for r in rows) == COUNTY_CDS_2026[county]
    for r in rows:
        assert r.dem > 0
        if r.contested:
            assert r.rep > 0
        else:
            assert r.cd == "NJ-08" and r.rep == 0
        assert r.dem + r.rep <= r.total


def test_burlington_clarity_house_does_not_double_count_write_ins() -> None:
    rows = {r.cd: r for r in clarity_house("BURLINGTON")}
    assert (rows["NJ-01"].dem, rows["NJ-01"].rep, rows["NJ-01"].total) == (
        5_833,
        2_371,
        8_225,
    )
    assert (rows["NJ-03"].dem, rows["NJ-03"].rep, rows["NJ-03"].total) == (
        105_442,
        51_864,
        160_656,
    )


def test_cumberland_clarity_house_matches_official_summary_pdf() -> None:
    pdf = PDF_DIR / "cumberland_official_summary.pdf"
    if not pdf.exists():
        pytest.skip(f"optional raw PDF not present: {pdf.name}")
    from_pdf = summary_pdf_house("CUMBERLAND", pdf)
    from_clarity = clarity_house("CUMBERLAND")
    assert len(from_pdf) == len(from_clarity) == 1
    assert (from_pdf[0].dem, from_pdf[0].rep, from_pdf[0].total) == (
        from_clarity[0].dem,
        from_clarity[0].rep,
        from_clarity[0].total,
    )


@pytest.mark.parametrize("county", SUMMARY_PDFS)
def test_summary_pdf_house_all_counties(county: str) -> None:
    path = PDF_DIR / f"{county.lower()}.pdf"
    if not path.exists():
        pytest.skip(f"optional raw PDF not present: {path.name}")
    rows = summary_pdf_house(county, path)
    assert tuple(r.cd for r in rows) == COUNTY_CDS_2026[county]
    for r in rows:
        assert r.dem > 0 and r.rep > 0 and r.dem + r.rep <= r.total


def test_bergen_house_pdf_parser() -> None:
    path = PDF_DIR / "bergen.pdf"
    if not path.exists():
        pytest.skip(f"optional raw PDF not present: {path.name}")
    rows = {r.cd: r for r in bergen_house(path)}
    assert (rows["NJ-05"].dem, rows["NJ-05"].rep, rows["NJ-05"].total) == (
        146_636,
        69_424,
        223_226,
    )
    assert (rows["NJ-09"].dem, rows["NJ-09"].rep, rows["NJ-09"].total) == (
        56_200,
        34_243,
        91_687,
    )


def test_warren_house_pdf_parser() -> None:
    rows = warren_house(PDF_DIR / "warren.pdf")
    assert len(rows) == 1
    r = rows[0]
    assert (r.cd, r.dem, r.rep, r.total) == ("NJ-07", 20_981, 20_568, 42_568)


def test_house_county_district_csv_covers_all_41_pairs() -> None:
    df = pd.read_csv(HOUSE_CD_CSV)
    expected_pairs = {
        (county, cd)
        for cd, spec in HOUSE_DISTRICTS_2026.items()
        for county in spec.counties
    }
    got_pairs = set(zip(df["county"], df["cd"], strict=True))
    assert len(df) == 41
    assert got_pairs == expected_pairs
    uncont = df[~df["contested"]]
    assert set(uncont["cd"]) == {"NJ-08"}
    assert (uncont["rep"] == 0).all()
    assert uncont["margin"].isna().all()


def test_district_totals_reconcile_with_county_house_totals(
    built_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    county_df, district_df = built_tables
    assert len(district_df) == 12
    assert set(district_df.index) == set(HOUSE_DISTRICTS_2026)
    # Contested 11-district House totals must match the sum of contested county rows.
    cont_d = district_df[district_df["contested"]]
    assert int(cont_d["dem"].sum()) == int(county_df["house26_dem"].sum())
    assert int(cont_d["rep"].sum()) == int(county_df["house26_rep"].sum())
    assert int(cont_d["total"].sum()) == int(county_df["house26_total"].sum())
    # All 12 districts must match all county House totals (including NJ-08).
    assert int(district_df["total"].sum()) == int(county_df["house26_all_total"].sum())


def test_senate_vs_house_county_table_structure_and_nj08_handling(
    built_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    county_df, _ = built_tables
    assert len(county_df) == 21
    assert list(county_df.index) == list(COUNTY_FIPS)

    nj08_counties = {"ESSEX", "HUDSON", "UNION"}
    assert set(county_df.index[county_df["has_uncontested_cd"]]) == nj08_counties
    # NJ-08 counties omit geographic-mismatched deltas; the other 18 have finite deltas.
    for col in (
        "sen_minus_house_margin",
        "sen_minus_house_dem",
        "sen_minus_house_rep",
        "swing_gov25_to_house26",
    ):
        assert county_df.loc[sorted(nj08_counties), col].isna().all(), col
        assert county_df.loc[~county_df["has_uncontested_cd"], col].notna().all(), col

    # County House turnout stays close to county Senate turnout (with larger roll-off in NJ-08).
    ratio = county_df["house26_all_total"] / county_df["sen26_total"]
    assert ratio.between(0.88, 1.03).all()


def test_ocean_county_outlier_numbers_and_rank(
    built_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    county_df, _ = built_tables
    contested = county_df[~county_df["has_uncontested_cd"]]
    assert contested["sen_minus_house_margin"].idxmax() == "OCEAN"

    ocean = county_df.loc["OCEAN"]
    assert (ocean["house26_dem"], ocean["house26_rep"], ocean["house26_total"]) == (
        82_914,
        133_851,
        217_467,
    )
    assert ocean["house26_margin"] == pytest.approx(-23.42, abs=0.01)
    assert ocean["sen_minus_house_margin"] == pytest.approx(15.17, abs=0.01)
    assert ocean["sen_minus_house_dem"] == 14_277
    assert ocean["sen_minus_house_rep"] == -18_774
    # Every other contested county is within [-7, +3] points.
    others = contested.drop("OCEAN")["sen_minus_house_margin"]
    assert others.max() < 3.0 and others.min() > -7.0


def test_outputs_and_markdown_render(
    built_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    county_df, district_df = built_tables
    assert OUT_COUNTY_CSV.exists() and OUT_DISTRICT_CSV.exists()
    md = render_markdown(county_df, district_df)
    for county in COUNTY_FIPS:
        assert county.title() in md
    for cd in HOUSE_DISTRICTS_2026:
        assert cd in md
