"""Reconciliation, parser, and GeoJSON tests for Story 03 (House Map & Bergen Split)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from src.house_story import (
    HOUSE_2022_PDF,
    HOUSE_2024_PDF,
    OUT_BERGEN_GEOJSON,
    OUT_BERGEN_MUNI_CSV,
    OUT_CDS_GEOJSON,
    OUT_COUNTY_CD_CSV,
    OUT_DISTRICTS_CSV,
    OUT_TEANECK_CSV,
    OUT_WEB_BERGEN_GEOJSON,
    OUT_WEB_CDS_GEOJSON,
    OUT_WEB_JSON,
    SEN_VS_HOUSE_CSV,
    build_house_tables,
    parse_nj11_special,
    parse_njdos_house_pdf,
)


def _as_int(val: Any) -> int:
    return int(val)


def _as_float(val: Any) -> float:
    return float(val)


@pytest.fixture(scope="module")
def house_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_house_tables()


def test_historical_house_pdfs_parse_all_12_districts() -> None:
    h22 = parse_njdos_house_pdf(HOUSE_2022_PDF)
    h24 = parse_njdos_house_pdf(HOUSE_2024_PDF)
    assert len(h22) == 12
    assert len(h24) == 12
    # Check key 2024 baselines (9D-3R: NJ-02, NJ-04, NJ-07 were R)
    rep_24 = {cd for cd, d in h24.items() if d.margin < 0}
    assert rep_24 == {"NJ-02", "NJ-04", "NJ-07"}
    assert h24["NJ-07"].margin == pytest.approx(-5.40, abs=0.01)
    assert h24["NJ-02"].margin == pytest.approx(-16.91, abs=0.01)
    assert h24["NJ-04"].margin == pytest.approx(-35.73, abs=0.01)
    assert h24["NJ-09"].margin == pytest.approx(4.89, abs=0.01)
    # Candidate names must not pick up wrapped "Counties" header lines
    for cd, d in h24.items():
        assert "Counties" not in d.dem_name, cd
        assert "Counties" not in d.rep_name, cd


def test_house_2026_flips_and_reconciliation(
    house_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    dist_df, ccd_df = house_tables
    assert len(dist_df) == 12
    assert len(ccd_df) == 41

    by_cd = dist_df.set_index("cd")
    # 11D-1R delegation: NJ-07 and NJ-02 flipped D, NJ-04 stayed R, NJ-08 uncontested D
    assert set(dist_df.loc[dist_df["flipped_2026"], "cd"]) == {"NJ-02", "NJ-07"}
    assert set(dist_df.loc[dist_df["winner_2026"] == "R", "cd"]) == {"NJ-04"}
    assert not bool(by_cd.loc["NJ-08", "contested_2026"])
    assert pd.isna(_as_float(by_cd.loc["NJ-08", "house26_margin"]))

    # Headline swings (certified NJ DOS)
    assert by_cd.loc["NJ-07", "house26_margin"] == pytest.approx(16.71, abs=0.01)
    assert by_cd.loc["NJ-07", "swing_house24_to_house26"] == pytest.approx(
        22.11, abs=0.02
    )
    assert by_cd.loc["NJ-02", "house26_margin"] == pytest.approx(3.30, abs=0.01)
    assert by_cd.loc["NJ-02", "swing_house24_to_house26"] == pytest.approx(
        20.21, abs=0.02
    )
    assert by_cd.loc["NJ-09", "swing_house24_to_house26"] == pytest.approx(
        30.68, abs=0.02
    )

    # Every county-district row sums back to the district total in all 3 years
    for yr in ("22", "24", "26"):
        grouped = ccd_df.groupby("cd")[f"house{yr}_total"].sum()
        for cd, tot in grouped.items():
            assert int(tot) == _as_int(by_cd.loc[str(cd), f"house{yr}_total"]), (cd, yr)

    # Rebecca Bennett won all 6 counties of NJ-07 in 2026
    nj07 = ccd_df[ccd_df["cd"] == "NJ-07"]
    assert len(nj07) == 6
    assert (nj07["house26_margin"] > 0).all()


def test_nj11_special_election_reconciles() -> None:
    sp = parse_nj11_special()
    assert sp["dem"] == 81_825
    assert sp["rep"] == 53_520
    assert sp["total"] == 135_970
    assert sp["margin"] == pytest.approx(20.82, abs=0.01)
    assert sum(int(c["total"]) for c in sp["by_county"]) == sp["total"]


def test_bergen_municipal_and_teaneck_outputs_reconcile() -> None:
    assert OUT_BERGEN_MUNI_CSV.exists()
    assert OUT_TEANECK_CSV.exists()
    muni_df = pd.read_csv(OUT_BERGEN_MUNI_CSV, dtype={"mun_code": str})
    teaneck_df = pd.read_csv(OUT_TEANECK_CSV)
    svh = pd.read_csv(SEN_VS_HOUSE_CSV).set_index("county")

    # 70 municipalities reconcile 100% against certified NJ DOS D/R totals
    # (bergen.pdf totals include 317 Senate and 367 House write-ins omitted by NJ DOS).
    assert len(muni_df) == 70
    assert int(muni_df["sen26_dem"].sum()) == _as_int(svh.loc["BERGEN", "sen26_dem"])
    assert int(muni_df["sen26_rep"].sum()) == _as_int(svh.loc["BERGEN", "sen26_rep"])
    assert (
        int(muni_df["sen26_total"].sum()) - _as_int(svh.loc["BERGEN", "sen26_total"])
        == 317
    )
    assert int(muni_df["house26_dem"].sum()) == _as_int(
        svh.loc["BERGEN", "house26_dem"]
    )
    assert int(muni_df["house26_rep"].sum()) == _as_int(
        svh.loc["BERGEN", "house26_rep"]
    )
    assert (
        int(muni_df["house26_total"].sum())
        - _as_int(svh.loc["BERGEN", "house26_total"])
        == 367
    )

    # NJ-05 vs NJ-09 decomposition within Bergen
    nj05 = muni_df[muni_df["cd"] == "NJ-05"]
    nj09 = muni_df[muni_df["cd"] == "NJ-09"]
    split = muni_df[muni_df["cd"] == "NJ-05+09"]
    assert len(nj05) == 46
    assert len(nj09) == 23
    assert list(split["municipality"]) == ["Maywood"]

    # Teaneck is the #1 Bergen municipal splitter
    by_muni = muni_df.set_index("municipality")
    assert by_muni["sen_minus_house_margin"].idxmin() == "Teaneck"
    assert _as_float(by_muni.loc["Teaneck", "sen_minus_house_margin"]) == pytest.approx(
        -26.52, abs=0.05
    )

    # Teaneck 23 districts spotlight: District 11 is a -95 pt mirror image of Lakewood D-27
    assert len(teaneck_df) == 23
    d11 = teaneck_df.set_index("district").loc[11]
    assert _as_int(d11["sen26_dem"]) == 234 and _as_int(d11["sen26_rep"]) == 516
    assert _as_int(d11["house26_dem"]) == 641 and _as_int(d11["house26_rep"]) == 171
    assert _as_float(d11["sen_minus_house_margin"]) == pytest.approx(-95.07, abs=0.1)


def test_geojson_and_web_bundle_completeness() -> None:
    for p in (
        OUT_DISTRICTS_CSV,
        OUT_COUNTY_CD_CSV,
        OUT_CDS_GEOJSON,
        OUT_WEB_CDS_GEOJSON,
        OUT_BERGEN_GEOJSON,
        OUT_WEB_BERGEN_GEOJSON,
        OUT_WEB_JSON,
    ):
        assert p.exists(), f"missing {p}"

    cds_geo: dict[str, Any] = json.loads(
        OUT_WEB_CDS_GEOJSON.read_text(encoding="utf-8")
    )
    bergen_geo: dict[str, Any] = json.loads(
        OUT_WEB_BERGEN_GEOJSON.read_text(encoding="utf-8")
    )
    bundle: dict[str, Any] = json.loads(OUT_WEB_JSON.read_text(encoding="utf-8"))

    assert len(cds_geo["features"]) == 12
    assert len(bergen_geo["features"]) == 70
    assert len(bundle["districts"]) == 12
    assert len(bundle["counties_18"]) == 18
    assert len(bundle["bergen_munis"]) == 70
    assert len(bundle["teaneck_precincts"]) == 23
    assert bundle["meta"]["delegation_2026"] == "11D–1R"
    assert bundle["counties_18"][0]["county"] == "Bergen"
    assert bundle["counties_18"][-1]["county"] == "Ocean"
