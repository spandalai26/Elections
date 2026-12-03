"""Reconciliation, correlation, and GeoJSON tests for the Two-Stage Wave pipeline."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from src.counties import COUNTY_FIPS
from src.two_stage_story import (
    ARCHETYPES,
    CONTEST_KEYS,
    COUNTY_MARGINS_CSV,
    OUT_ARCHETYPES_CSV,
    OUT_COUNTIES_CSV,
    OUT_GEOJSON,
    OUT_WEB_GEOJSON,
    OUT_WEB_JSON,
    build_archetype_table,
    build_county_geojson,
    build_county_table,
    build_web_bundle,
)


@pytest.fixture(scope="module")
def built_data() -> tuple[
    pd.DataFrame, pd.DataFrame, dict[str, dict[str, float | int]], dict[str, Any]
]:
    counties, statewide = build_county_table()
    archetypes = build_archetype_table(counties)
    bundle = build_web_bundle(counties, archetypes, statewide)
    return counties, archetypes, statewide, bundle


def test_archetypes_partition_all_21_counties_exactly() -> None:
    assigned = [c for a in ARCHETYPES for c in a.counties]
    assert len(assigned) == 21
    assert len(set(assigned)) == 21
    assert set(assigned) == set(COUNTY_FIPS)


def test_statewide_and_archetype_vote_totals_reconcile(
    built_data: tuple[
        pd.DataFrame, pd.DataFrame, dict[str, dict[str, float | int]], dict[str, Any]
    ],
) -> None:
    counties, archetypes, statewide, _ = built_data
    raw_cm = pd.read_csv(COUNTY_MARGINS_CSV).set_index("county")
    base_arch = archetypes[archetypes["archetype_key"] != "shore_exurban_r_ex_ocean"]
    assert len(base_arch) == 6
    assert int(base_arch["n_counties"].sum()) == 21

    for k in CONTEST_KEYS:
        assert int(counties[f"{k}_dem"].sum()) == int(raw_cm[f"{k}_dem"].sum()), k
        assert int(counties[f"{k}_rep"].sum()) == int(raw_cm[f"{k}_rep"].sum()), k
        assert int(counties[f"{k}_total"].sum()) == int(raw_cm[f"{k}_total"].sum()), k
        assert int(base_arch[f"{k}_dem"].sum()) == int(statewide[k]["dem"]), k
        assert int(base_arch[f"{k}_rep"].sum()) == int(statewide[k]["rep"]), k
        assert int(base_arch[f"{k}_total"].sum()) == int(statewide[k]["total"]), k

    assert float(base_arch["sen26_vote_share_pct"].sum()) == pytest.approx(
        100.0, abs=0.01
    )


def test_two_stage_wave_headline_metrics_and_correlations(
    built_data: tuple[
        pd.DataFrame, pd.DataFrame, dict[str, dict[str, float | int]], dict[str, Any]
    ],
) -> None:
    _, _, _, bundle = built_data
    sw = bundle["statewide"]
    assert sw["gov17"]["margin"] == pytest.approx(14.13, abs=0.01)
    assert sw["pres20"]["margin"] == pytest.approx(15.94, abs=0.01)
    assert sw["sen20"]["margin"] == pytest.approx(16.31, abs=0.01)
    assert sw["gov21"]["margin"] == pytest.approx(3.22, abs=0.01)
    assert sw["pres24"]["margin"] == pytest.approx(5.91, abs=0.01)
    assert sw["sen24"]["margin"] == pytest.approx(9.62, abs=0.01)
    assert sw["gov25"]["margin"] == pytest.approx(14.36, abs=0.01)
    assert sw["sen26"]["margin"] == pytest.approx(27.87, abs=0.01)

    swings = bundle["statewide_swings"]
    assert swings["pres24_to_gov25"] == pytest.approx(8.45, abs=0.02)
    assert swings["gov25_to_sen26"] == pytest.approx(13.51, abs=0.02)
    assert swings["pres24_to_sen26"] == pytest.approx(21.96, abs=0.02)
    assert swings["sen20_to_sen26"] == pytest.approx(11.56, abs=0.02)
    assert swings["gov21_to_gov25"] == pytest.approx(11.14, abs=0.02)
    assert swings["gov17_to_gov25"] == pytest.approx(0.23, abs=0.02)

    corr = bundle["correlations"]
    # Stage 1 rubber-band test: strong negative correlation (~ -0.85, slope ~ -1.00)
    assert corr["stage1_vs_2024"]["r"] == pytest.approx(-0.845, abs=0.005)
    assert corr["stage1_vs_2024"]["slope"] == pytest.approx(-1.003, abs=0.01)
    # Stage 2: NOT a rubber band
    assert corr["stage2_vs_2024"]["r"] == pytest.approx(0.139, abs=0.005)
    assert corr["stage2_vs_2024_ex_ocean"]["r"] == pytest.approx(0.178, abs=0.005)
    assert corr["stage1_vs_stage2"]["r"] == pytest.approx(-0.397, abs=0.005)


def test_county_geojson_covers_all_21_counties_with_valid_fips(
    built_data: tuple[
        pd.DataFrame, pd.DataFrame, dict[str, dict[str, float | int]], dict[str, Any]
    ],
) -> None:
    counties, _, _, _ = built_data
    gj = build_county_geojson(counties)
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 21
    fips_set = {f["properties"]["fips"] for f in gj["features"]}
    assert fips_set == set(COUNTY_FIPS.values())
    for feat in gj["features"]:
        assert feat["geometry"]["type"] in {"Polygon", "MultiPolygon"}
        p = feat["properties"]
        for key in (
            "county",
            "arch_key",
            "pres24",
            "gov25",
            "sen26",
            "sw20_24",
            "sw24_25",
            "sw25_26",
            "sw_s20_26",
            "sw_g21_25",
            "rel_g17_25",
        ):
            assert key in p


def test_generated_two_stage_artifacts_exist_and_are_valid() -> None:
    for path in (
        OUT_COUNTIES_CSV,
        OUT_ARCHETYPES_CSV,
        OUT_GEOJSON,
        OUT_WEB_GEOJSON,
        OUT_WEB_JSON,
    ):
        assert path.exists(), f"missing artifact {path}"

    bundle = json.loads(OUT_WEB_JSON.read_text(encoding="utf-8"))
    assert len(bundle["counties"]) == 21
    assert len(bundle["archetypes"]) == 7
    assert len(bundle["contests"]) == 8

    gj = json.loads(OUT_WEB_GEOJSON.read_text(encoding="utf-8"))
    assert len(gj["features"]) == 21
