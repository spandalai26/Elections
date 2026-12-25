"""Reconciliation, errata, regression, and GeoJSON tests for Story 05 (564 Towns)."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
import pytest

from src.counties import COUNTY_FIPS
from src.municipal_data import OUT_CROSSWALK_CSV, OUT_PANEL_CSV, PROCESSED, ROOT
from src.municipal_story import (
    OUT_GEOJSON,
    OUT_REG_SUMMARY_CSV,
    OUT_WEB_GEOJSON,
    OUT_WEB_JSON,
    build_all,
)


def _as_int(val: Any) -> int:
    return int(val)


def _as_float(val: Any) -> float:
    return float(val)


def test_crosswalk_covers_all_564_municipalities_with_valid_keys() -> None:
    assert OUT_CROSSWALK_CSV.exists()
    cw = pd.read_csv(
        OUT_CROSSWALK_CSV,
        dtype={"mun_code": str, "geoid": str, "county_fips": str},
    )
    assert len(cw) == 564
    assert cw["mun_code"].nunique() == 564
    assert cw["geoid"].nunique() == 564
    assert set(cw["county"]) == set(COUNTY_FIPS)
    assert all(re.fullmatch(r"\d{4}", c) for c in cw["mun_code"])
    assert all(re.fullmatch(r"34\d{8}", g) for g in cw["geoid"])
    # Pine Valley (0429) merged into Pine Hill (0428) in 2022
    assert "0429" not in set(cw["mun_code"])
    assert "0428" in set(cw["mun_code"])
    assert cw["electric_utility"].notna().all()


def test_municipal_panel_reconciles_with_county_totals_and_errata_fixes() -> None:
    assert OUT_PANEL_CSV.exists()
    df = pd.read_csv(
        OUT_PANEL_CSV,
        dtype={"mun_code": str, "geoid": str, "county_fips": str},
    )
    cm = pd.read_csv(PROCESSED / "county_margins.csv").set_index("county")
    assert len(df) == 564
    assert df["effective_tax_rate_2025"].notna().all()
    assert df["hispanic_pct"].notna().all()
    assert df["asian_pct"].notna().all()
    assert df["college_pct"].notna().all()

    # Municipal sums stay strictly <= certified county totals (diff = Federal Overseas rows)
    # and account for >= 99.0% of county votes in every single county and contest.
    for prefix in ("pres20", "sen20", "pres24", "gov25", "sen26"):
        muni_sum = df.groupby("county")[f"{prefix}_total"].sum()
        for county in COUNTY_FIPS:
            exp = _as_int(cm.loc[county, f"{prefix}_total"])
            got = _as_int(muni_sum.loc[county])
            assert 0.99 * exp <= got <= exp, (prefix, county, got, exp)

    # Verify zero transposed rows remain across all >=100-vote municipalities
    big = df[df["sen26_total"] >= 100]
    cont = big[big["house26_contested"]]
    h_ratio = cont["house26_total"] / cont["sen26_total"]
    assert h_ratio.between(0.88, 1.08).all(), cont[~h_ratio.between(0.88, 1.08)][
        ["mun_code", "county", "mun_short", "sen26_total", "house26_total"]
    ]

    c25_ratio = big["cast_25"] / big["gov25_total"]
    assert c25_ratio.between(0.95, 1.25).all(), big[~c25_ratio.between(0.95, 1.25)][
        ["mun_code", "county", "mun_short", "cast_25", "gov25_total"]
    ]

    # Explicitly verify the 4 NJ DOS PDF errata corrections
    by_code = df.set_index("mun_code")
    # 1. Camden 2025 Gov Haddon trio
    assert (
        _as_int(by_code.loc["0416", "gov25_total"])
        > _as_int(by_code.loc["0417", "gov25_total"])
        > _as_int(by_code.loc["0418", "gov25_total"])
    )
    # 2. Burlington 2025 Ballots Cast Medford vs Medford Lakes
    assert _as_int(by_code.loc["0320", "cast_25"]) > 12_000
    assert _as_int(by_code.loc["0321", "cast_25"]) < 3_000
    # 3. Monmouth 2026 NJ-06 Neptune Twp vs Neptune City
    assert _as_int(by_code.loc["1335", "house26_total"]) > 10_000
    assert _as_int(by_code.loc["1336", "house26_total"]) < 2_500
    # 4. Ocean 2026 NJ-02 Seaside Park vs Seaside Heights
    assert _as_int(by_code.loc["1527", "house26_total"]) == 524
    assert _as_int(by_code.loc["1528", "house26_total"]) == 1_166


def test_story05_models_correlations_and_four_split_clusters() -> None:
    payload, reg_df, geojson = build_all()
    meta = payload["meta"]
    assert meta["n_towns"] == 564
    assert meta["d_won_2024"] == 252
    assert meta["d_won_2025"] == 301
    assert meta["d_won_2026"] == 392
    assert meta["flipped_r_to_d_24_26"] == 139
    assert meta["towns_swung_d_24_26"] == 559

    # Collinearity check: all core predictors VIF < 5.0
    for col, vif in meta["vifs"].items():
        assert vif < 5.0, (col, vif)

    # Headline correlations
    corr = meta["correlations"]
    assert corr["stage1_vs_2024"]["r"] == pytest.approx(-0.775, abs=0.01)
    assert abs(corr["stage1_vs_stage2_hse"]["r"]) < 0.05
    assert corr["hisp_vs_stage1"]["r"] > 0.80
    assert abs(corr["etr_vs_stage2_hse"]["r"]) < 0.05

    # Headline model R^2 contrast: Act I (0.81) vs Act II House (0.24)
    models = payload["models"]
    assert models["trump_20_24"]["r2"] == pytest.approx(0.767, abs=0.01)
    assert models["stage1_24_25"]["r2"] == pytest.approx(0.810, abs=0.01)
    assert models["stage2_hse_25_26"]["r2"] == pytest.approx(0.240, abs=0.01)
    assert models["stage2_sen_25_26"]["r2"] == pytest.approx(0.554, abs=0.01)
    assert models["booker_20_26"]["r2"] == pytest.approx(0.477, abs=0.01)
    assert len(reg_df) > 60

    # Four statewide ticket-splitting clusters verified
    pro_b = {r["town"]: r["gap"] for r in payload["top_pro_booker"]}
    pro_h = {r["town"]: r["gap"] for r in payload["top_pro_house"]}
    assert pro_b["Lakewood"] == pytest.approx(84.11, abs=0.1)
    assert pro_b["Millburn"] == pytest.approx(21.48, abs=0.1)
    assert pro_h["Deal"] == pytest.approx(-62.80, abs=0.1)
    assert pro_h["West Long Branch"] == pytest.approx(-29.07, abs=0.1)
    assert pro_h["Teaneck"] == pytest.approx(-26.57, abs=0.1)

    assert len(geojson["features"]) == 564


def test_generated_story05_artifacts_exist_and_are_valid() -> None:
    for p in (
        OUT_CROSSWALK_CSV,
        OUT_PANEL_CSV,
        OUT_REG_SUMMARY_CSV,
        OUT_GEOJSON,
        OUT_WEB_GEOJSON,
        OUT_WEB_JSON,
        ROOT / "docs" / "564-towns.html",
    ):
        assert p.exists(), f"missing {p}"

    bundle: dict[str, Any] = json.loads(OUT_WEB_JSON.read_text(encoding="utf-8"))
    assert len(bundle["towns"]) == 564
    assert len(bundle["split_clusters"]) == 4
    assert len(bundle["models"]) == 6

    gj: dict[str, Any] = json.loads(OUT_WEB_GEOJSON.read_text(encoding="utf-8"))
    assert len(gj["features"]) == 564
