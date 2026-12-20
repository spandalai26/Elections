"""Reconciliation and geometry tests for the Ocean County 2020-2026 story pipeline."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from src.build_county_table import PROCESSED
from src.ocean_story import (
    OCEAN_MUNICIPALITIES,
    OUT_GEOJSON,
    OUT_MUNICIPAL_CSV,
    OUT_PRECINCTS_CSV,
    OUT_WEB_GEOJSON,
    OUT_WEB_JSON,
    TOP4_VAAD_CORRIDOR,
    build_municipal_table,
    build_precinct_geojson,
    decode_polyline,
    parse_ocean_2026_precincts,
)


@pytest.fixture(scope="module")
def ocean_precincts() -> pd.DataFrame:
    return parse_ocean_2026_precincts()


@pytest.fixture(scope="module")
def ocean_municipal(ocean_precincts: pd.DataFrame) -> pd.DataFrame:
    return build_municipal_table(ocean_precincts)


def _as_int(v: Any) -> int:
    return int(v)


def _as_float(v: Any) -> float:
    return float(v)


def test_ocean_2026_precincts_reconcile_with_county_totals(
    ocean_precincts: pd.DataFrame,
) -> None:
    assert len(ocean_precincts) == 420
    physical = ocean_precincts[ocean_precincts["municipality"] != "Overseas"]
    assert len(physical) == 418
    assert set(physical["municipality"]) == set(OCEAN_MUNICIPALITIES)

    # Reconcile exact Senate & House D/R sums with certified sen26_vs_house26_county.csv.
    # Clarity precinct totals include scatter write-ins (337 Senate, 237 House) omitted by NJ DOS.
    svh = pd.read_csv(PROCESSED / "sen26_vs_house26_county.csv").set_index("county")
    ocean = svh.loc["OCEAN"]
    assert int(ocean_precincts["sen26_dem"].sum()) == _as_int(ocean["sen26_dem"])
    assert int(ocean_precincts["sen26_rep"].sum()) == _as_int(ocean["sen26_rep"])
    assert (
        int(ocean_precincts["sen26_total"].sum()) - _as_int(ocean["sen26_total"]) == 337
    )
    assert int(ocean_precincts["house26_dem"].sum()) == _as_int(ocean["house26_dem"])
    assert int(ocean_precincts["house26_rep"].sum()) == _as_int(ocean["house26_rep"])
    assert (
        int(ocean_precincts["house26_total"].sum()) - _as_int(ocean["house26_total"])
        == 237
    )


def test_ocean_historical_municipal_baselines_reconcile_with_county_margins(
    ocean_municipal: pd.DataFrame,
) -> None:
    cm = pd.read_csv(PROCESSED / "county_margins.csv").set_index("county")
    ocean_cm = cm.loc["OCEAN"]
    munis = ocean_municipal.loc[list(OCEAN_MUNICIPALITIES)]

    # 2020 Clarity includes write-ins (381 in Senate, 1,230 in Pres) while NJ DOS omits write-ins,
    # so DEM and REP must match NJ DOS to the exact single vote.
    for key in ("pres20", "sen20", "pres24", "sen24", "gov25"):
        assert int(munis[f"{key}_dem"].sum()) == _as_int(ocean_cm[f"{key}_dem"]), key
        assert int(munis[f"{key}_rep"].sum()) == _as_int(ocean_cm[f"{key}_rep"]), key
    # 2024 and 2025 NJ DOS municipal PDFs match NJ DOS county totals exactly.
    for key in ("pres24", "sen24", "gov25"):
        assert int(munis[f"{key}_total"].sum()) == _as_int(ocean_cm[f"{key}_total"]), (
            key
        )


def test_lakewood_and_corridor_story_metrics(ocean_municipal: pd.DataFrame) -> None:
    lk = ocean_municipal.loc["Lakewood"]
    assert (lk["gov25_dem"], lk["gov25_rep"]) == (3_900, 36_803)
    assert lk["gov25_margin"] == pytest.approx(-80.73, abs=0.01)
    assert (lk["sen20_dem"], lk["sen20_rep"]) == (6_686, 26_893)
    assert lk["sen20_margin"] == pytest.approx(-59.69, abs=0.01)
    assert (lk["sen26_dem"], lk["sen26_rep"]) == (12_909, 9_436)
    assert (lk["house26_dem"], lk["house26_rep"]) == (3_655, 19_701)
    assert lk["sen_minus_house_margin"] == pytest.approx(83.96, abs=0.02)
    assert lk["booker_d_surplus"] == 9_254

    top4_surplus = int(
        ocean_municipal.loc[list(TOP4_VAAD_CORRIDOR), "booker_d_surplus"].sum()
    )
    total_surplus = int(ocean_municipal["booker_d_surplus"].sum())
    assert top4_surplus == 13_266
    assert total_surplus == 14_277
    assert top4_surplus / total_surplus == pytest.approx(0.9292, abs=0.001)


def test_lakewood_district_27_extreme_split(ocean_precincts: pd.DataFrame) -> None:
    d27 = ocean_precincts.set_index("precinct").loc["Lakewood District 27"]
    assert (_as_int(d27["house26_dem"]), _as_int(d27["house26_rep"])) == (0, 306)
    assert (_as_int(d27["sen26_dem"]), _as_int(d27["sen26_rep"])) == (212, 72)
    assert _as_float(d27["sen_minus_house_margin"]) > 148.0


def test_precinct_geojson_covers_all_418_precincts_in_ocean_bbox(
    ocean_precincts: pd.DataFrame,
) -> None:
    gj = build_precinct_geojson(ocean_precincts)
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 418
    for feat in gj["features"]:
        gtype = feat["geometry"]["type"]
        assert gtype in {"Polygon", "MultiPolygon"}
        props = feat["properties"]
        assert props["m"] in OCEAN_MUNICIPALITIES
        assert props["cd"] in {"NJ-02", "NJ-04"}

    # Quick sanity check on decode_polyline closing the ring
    ring = decode_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@")
    assert ring[0] == ring[-1]
    assert len(ring) == 4


def test_generated_story_artifacts_exist_and_are_valid_json() -> None:
    assert OUT_PRECINCTS_CSV.exists()
    assert OUT_MUNICIPAL_CSV.exists()
    assert OUT_GEOJSON.exists()
    assert OUT_WEB_JSON.exists()
    assert OUT_WEB_GEOJSON.exists()
    bundle = json.loads(OUT_WEB_JSON.read_text(encoding="utf-8"))
    assert len(bundle["counties"]) == 21
    assert len(bundle["municipalities"]) == 33
    assert len(bundle["groups"]) == 7
    rest = next(
        g for g in bundle["groups"] if g["label"] == "Other 29 Munis + Overseas"
    )
    for key in (
        "pres20",
        "sen20",
        "house20",
        "pres24",
        "sen24",
        "gov25",
        "house26",
        "comm26",
        "sen26",
    ):
        assert key in rest
    web_gj = json.loads(OUT_WEB_GEOJSON.read_text(encoding="utf-8"))
    assert len(web_gj["features"]) == 418
