"""End-to-end test on a synthetic state where the right answer is known.

16x16 grid of blocks, 4x4-block precincts (16 precincts).
Old plan: 4 vertical stripes. New plan: 4 horizontal stripes. Precincts nest in both,
so re-aggregation must be exact. D share rises west → east, so the old (vertical) plan
yields a different seat count than the new (horizontal) plan from the same votes.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import build_geo  # noqa: E402
import run  # noqa: E402
from flcf import io, mapviz, metrics  # noqa: E402

N, P = 16, 4  # grid size, precinct size in blocks


def build_state(tmp: Path) -> dict:
    rng = np.random.default_rng(7)
    crs = "EPSG:3086"
    cell = 1000.0
    blocks, old_bef, new_bef = [], [], []
    for r in range(N):
        for c in range(N):
            geoid = f"12001{r:04d}{c:06d}"
            blocks.append({"GEOID20": geoid, "VAP": int(rng.integers(50, 150)),
                           "geometry": box(c * cell, r * cell, (c + 1) * cell, (r + 1) * cell)})
            old_bef.append((geoid, c // P + 1))
            new_bef.append((geoid, r // P + 1))
    gpd.GeoDataFrame(blocks, crs=crs).to_file(tmp / "blocks.gpkg")
    pd.DataFrame(old_bef).to_csv(tmp / "old.txt", index=False, header=False)
    pd.DataFrame(new_bef).to_csv(tmp / "new.txt", index=False, header=False)

    precincts, results = [], []
    for pr in range(N // P):
        for pc in range(N // P):
            name = f"{pr}{pc}"
            precincts.append({"county": "Synth", "precinct": name,
                              "geometry": box(pc * P * cell, pr * P * cell, (pc + 1) * P * cell, (pr + 1) * P * cell)})
            total = 1000
            d_share = 0.30 + 0.12 * pc  # 0.30, 0.42, 0.54, 0.66 by column
            district_new = pr + 1
            for contest, share in (("Governor", d_share), ("U.S. House", d_share + 0.02)):
                d = round(total * share)
                r = total - d
                if contest == "U.S. House" and district_new == 4:
                    d = 0  # FL-4 (new) is uncontested by Democrats
                results += [
                    {"county": "Synth", "precinct": name, "contest": contest, "party": "DEM", "votes": d,
                     "district": district_new if contest == "U.S. House" else None},
                    {"county": "Synth", "precinct": name, "contest": contest, "party": "REP", "votes": r,
                     "district": district_new if contest == "U.S. House" else None},
                ]
    gpd.GeoDataFrame(precincts, crs=crs).to_file(tmp / "precincts.gpkg")
    pd.DataFrame(results).to_csv(tmp / "results.csv", index=False)

    # District shapes for the map
    for plan, col in (("old", "x"), ("new", "y")):
        shapes = []
        for k in range(N // P):
            g = box(k * P * cell, 0, (k + 1) * P * cell, N * cell) if col == "x" else \
                box(0, k * P * cell, N * cell, (k + 1) * P * cell)
            shapes.append({"district": k + 1, "geometry": g})
        gpd.GeoDataFrame(shapes, crs=crs).to_file(tmp / f"{plan}_shapes.gpkg")

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["data"] = {"results_csv": "results.csv", "precincts": "precincts.gpkg", "blocks": "blocks.gpkg",
                   "bef_old": "old.txt", "bef_new": "new.txt",
                   "districts_old": "old_shapes.gpkg", "districts_new": "new_shapes.gpkg"}
    cfg["contests"]["proxies"] = {"governor": "Governor"}
    (tmp / "config.yaml").write_text(yaml.safe_dump(cfg))
    return cfg


def test_end_to_end(tmp_path):
    build_state(tmp_path)
    run.main(str(tmp_path / "config.yaml"))
    out = tmp_path / "out"

    comp = pd.read_csv(out / "district_comparison.csv")
    gov_old = comp[(comp.plan == "old") & (comp.votes == "governor")].set_index("district")

    # Old plan = columns. Each column holds 4 precincts × 1000 votes at a known D share.
    for col in range(4):
        expected = 4 * round(1000 * (0.30 + 0.12 * col))
        assert abs(gov_old.loc[col + 1, "D"] - expected) < 1e-6

    m = json.loads((out / "metrics.json").read_text())
    # Old (vertical) plan sorts by D share: 2 D seats. New (horizontal) plan: every row ≈ 48% D → 0 D seats.
    assert m["old/governor"]["seats"] == {"D": 2, "R": 2}
    assert m["new/governor"]["seats"] == {"D": 0, "R": 4}
    assert m["_meta"]["imputed_house_districts"] == [4]

    val = pd.read_csv(out / "validation.csv")
    assert val["pass"].all() and len(val) == 3

    # Imputed FL-4 should look like the other rows (~50% D), not 0%
    house_new = comp[(comp.plan == "new") & (comp.votes == "house")].set_index("district")
    assert 0.45 < house_new.loc[4, "d_share"] < 0.55

    curve = pd.read_csv(out / "swing_curve.csv")
    assert curve[(curve.plan == "new") & (curve.votes == "governor")]["d_seats"].is_monotonic_increasing
    assert (out / "map.html").exists()


def test_off_ballot_uncontested_house_imputed(tmp_path):
    """Uncontested districts absent from the ballot (Florida FL-10 style) are still imputed."""
    build_state(tmp_path)
    res = pd.read_csv(tmp_path / "results.csv")
    res = res[~((res["contest"] == "U.S. House") & (res["district"] == 4))]
    res.to_csv(tmp_path / "results.csv", index=False)

    run.main(str(tmp_path / "config.yaml"))
    out = tmp_path / "out"
    m = json.loads((out / "metrics.json").read_text())
    assert m["_meta"]["imputed_house_districts"] == [4]

    comp = pd.read_csv(out / "district_comparison.csv")
    house_new = comp[(comp.plan == "new") & (comp.votes == "house")].set_index("district")
    assert 0.45 < house_new.loc[4, "d_share"] < 0.55
    assert np.isclose(house_new.loc[4, "D"] + house_new.loc[4, "R"], 4000.0, atol=1e-3)
    # Old districts overlapping imputed new FL-4 are also flagged
    house_old = comp[(comp.plan == "old") & (comp.votes == "house")]
    assert house_old["imputed_house"].all()


def test_load_bef_strips_whitespace_and_drops_district_zero(tmp_path):
    bef_file = tmp_path / "bef.txt"
    bef_file.write_text(
        "BLOCKID,DISTRICT\n"
        " 120010001001000 , 01 \n"
        "120010001001001, 00\n"
        "120010001001002, 2\n"
        ",\n"
    )
    s = io.load_bef(bef_file)
    assert list(s.index) == ["120010001001000", "120010001001002"]
    assert list(s.values) == [1, 2]


def test_mapviz_handles_missing_margin(tmp_path):
    shapes = gpd.GeoDataFrame(
        {"district": [1, 2], "geometry": [box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)]},
        crs="EPSG:3086",
    )
    # District 2 missing from results -> NaN margin
    res = pd.DataFrame({"D": [600.0], "R": [400.0], "margin_pts": [20.0], "winner": ["D"]}, index=pd.Index([1], name="district"))
    out_html = tmp_path / "map.html"
    mapviz.build_map({"test": (shapes, res)}, str(out_html))
    html = out_html.read_text(encoding="utf-8")
    assert "FL-2: N/A" in html


def test_metrics_edge_cases():
    df_nan = pd.DataFrame({"D": [0.0], "R": [0.0], "d_share": [np.nan], "margin_pts": [np.nan]})
    with pytest.raises(ValueError, match="NaN"):
        metrics.seats(df_nan)
    assert np.isnan(metrics.efficiency_gap(df_nan))
    assert np.isnan(metrics.statewide_d_share(df_nan))


def test_build_geo_handles_case_and_dtype(tmp_path):
    crs = "EPSG:3086"
    old_g = gpd.GeoDataFrame({"DISTRICT": ["01", "02"], "geometry": [box(0, 0, 100, 100), box(100, 0, 200, 100)]}, crs=crs)
    new_g = gpd.GeoDataFrame({"district": [1, 2], "geometry": [box(0, 0, 100, 100), box(100, 0, 250, 100)]}, crs=crs)
    old_g.to_file(tmp_path / "old.gpkg")
    new_g.to_file(tmp_path / "new.gpkg")

    unchanged, ov = build_geo.compute_overlap(tmp_path / "old.gpkg", tmp_path / "new.gpkg", tmp_path / "out")
    assert unchanged == [1]
    assert (tmp_path / "out" / "overlap.csv").exists()
    assert set(ov["old"]) == {1, 2}
