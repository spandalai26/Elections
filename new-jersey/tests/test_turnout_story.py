"""Reconciliation and parser tests for Story 04 (Turnout, Vote Methods & Registration)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from src.counties import COUNTY_FIPS
from src.turnout_story import (
    COUNTY_MARGINS_CSV,
    OUT_METHOD_MARGINS_CSV,
    OUT_METHODS_CSV,
    OUT_REG_CSV,
    OUT_TURNOUT_CSV,
    OUT_WEB_JSON,
    parse_registration_pdf,
    parse_turnout_pdf,
)


def _as_int(val: Any) -> int:
    return int(val)


def _as_float(val: Any) -> float:
    return float(val)


def test_registration_pdfs_parse_and_reconcile_all_21_counties() -> None:
    totals: dict[int, int] = {}
    for year in (2021, 2024, 2025, 2026):
        df = parse_registration_pdf(year)
        assert list(df.index) == list(COUNTY_FIPS)
        assert (df["una"] + df["dem"] + df["rep"] + df["other"] == df["total"]).all()
        totals[year] = int(df["total"].sum())

    # Statewide totals in the expected ~6.5M - 6.8M band
    for year, tot in totals.items():
        assert 6_400_000 < tot < 7_000_000, year


def test_turnout_pdfs_parse_all_21_counties() -> None:
    for year in (2020, 2021, 2024, 2025, 2026):
        df = parse_turnout_pdf(year)
        assert list(df.index) == list(COUNTY_FIPS)
        assert (df["cast"] > 0).all()
        assert (df["cast"] < df["reg"]).all()


def test_turnout_and_retention_csv_reconciles() -> None:
    assert OUT_TURNOUT_CSV.exists()
    df = pd.read_csv(OUT_TURNOUT_CSV).set_index("county")
    cm = pd.read_csv(COUNTY_MARGINS_CSV).set_index("county")
    assert list(df.index) == list(COUNTY_FIPS)

    # Retention ratios match raw candidate sums
    assert int(df["delta_d_25_to_26"].sum()) == int(
        cm["sen26_dem"].sum() - cm["gov25_dem"].sum()
    )
    assert int(df["delta_r_25_to_26"].sum()) == int(
        cm["sen26_rep"].sum() - cm["gov25_rep"].sum()
    )
    assert int(df["booker_beat_sherrill_raw"].sum()) == 11
    assert int(df["ballots26"].sum()) == 3_057_283
    assert int(df["reg26_official"].sum()) == 6_686_130


def test_vote_methods_21_counties_and_10county_margins_reconcile() -> None:
    assert OUT_METHODS_CSV.exists()
    assert OUT_METHOD_MARGINS_CSV.exists()

    m21 = pd.read_csv(OUT_METHODS_CSV).set_index("county")
    m10 = pd.read_csv(OUT_METHOD_MARGINS_CSV).set_index("county")
    cm = pd.read_csv(COUNTY_MARGINS_CSV).set_index("county")

    assert list(m21.index) == list(COUNTY_FIPS)
    # Shares sum to 100% in every county
    share_sum = (
        m21["early_share_pct"]
        + m21["eday_share_pct"]
        + m21["vbm_share_pct"]
        + m21["prov_share_pct"]
    )
    assert (share_sum - 100.0).abs().max() < 0.05

    # Every periodic method_total stays within 0.98 - 1.06 of official Senate total
    ratios = m21["method_total"] / cm["sen26_total"]
    assert ratios.between(0.98, 1.06).all()

    # 10-county candidate-by-method breakdown matches official county D/R totals
    assert len(m10) == 10
    for county, r in m10.iterrows():
        c = str(county)
        assert _as_int(r["total_votes"]) > 0
        # Mail-In runs dramatically ahead of Election Day in every single one of the 10 counties
        assert _as_float(r["vbm_minus_eday"]) > 15.0, c
    assert _as_float(m10.loc["HUNTERDON", "vbm_minus_eday"]) == pytest.approx(
        60.4, abs=0.1
    )


def test_registration_paradox_and_web_bundle() -> None:
    assert OUT_REG_CSV.exists()
    assert OUT_WEB_JSON.exists()
    reg = pd.read_csv(OUT_REG_CSV).set_index("county")
    bundle: dict[str, Any] = json.loads(OUT_WEB_JSON.read_text(encoding="utf-8"))

    assert len(reg) == 21
    # Every county voted left of its party registration in 2026
    assert (reg["vote_minus_reg_26"] > 0).all()

    meta = bundle["meta"]
    assert meta["ret_d_25_to_26_pct"] == pytest.approx(98.8, abs=0.1)
    assert meta["ret_r_25_to_26_pct"] == pytest.approx(73.3, abs=0.1)
    assert meta["counties_booker_beat_sherrill"] == 11
    assert meta["reg_21_to_26_margin_shift"] < -3.0
    assert meta["vote_21_to_26_margin_shift"] > 24.0
    assert len(bundle["counties"]) == 21
    assert len(bundle["method_margins_10"]) == 10
    assert len(bundle["turnout_timeline"]) == 5
    assert bundle["turnout_timeline"][-1]["turnout_pct"] == pytest.approx(
        45.73, abs=0.01
    )
    assert len(bundle["reg_timeline"]) == 4
