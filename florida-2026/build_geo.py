"""District overlap between the 2022 and 2026 plans, and which districts are unchanged.

python build_geo.py --old data/plans/P000C0109/P000C0109.shp --new data/plans/EOGPCRP2026.shp --out out_florida
Writes overlap.csv (area shares both ways) and prints districts whose lines barely moved: those are the
--anchor list for run_florida.py.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd


def _load_plan(path: str | Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path).to_crs("EPSG:3086")
    dist_col = next((c for c in gdf.columns if c.lower() == "district"), None)
    if dist_col is None:
        raise ValueError(f"no district column found in {path}: {list(gdf.columns)}")
    gdf = gdf[[dist_col, "geometry"]].rename(columns={dist_col: "district"})
    gdf["district"] = pd.to_numeric(gdf["district"], errors="raise").astype(int)
    if gdf["district"].duplicated().any():
        gdf = gdf.dissolve(by="district", as_index=False)
    return gdf.set_index("district").sort_index()


def compute_overlap(old_path: str | Path, new_path: str | Path, out_dir: str | Path = "out_florida",
                    unchanged_tol: float = 0.015) -> tuple[list[int], pd.DataFrame]:
    o = _load_plan(old_path)
    n = _load_plan(new_path)

    unchanged = [
        int(d) for d in o.index
        if d in n.index and o.geometry[d].symmetric_difference(n.geometry[d]).area / o.geometry[d].area < unchanged_tol
    ]

    ix = gpd.overlay(o.reset_index(), n.reset_index(), how="intersection", keep_geom_type=True)
    ix["area"] = ix.area
    ix["share_of_old"] = ix["area"] / ix.groupby("district_1")["area"].transform("sum")
    ix["share_of_new"] = ix["area"] / ix.groupby("district_2")["area"].transform("sum")
    out = ix.rename(columns={"district_1": "old", "district_2": "new"})[["old", "new", "share_of_old", "share_of_new"]]
    out = out[(out.share_of_old > 0.02) | (out.share_of_new > 0.02)].round(3).sort_values(["old", "new"])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path / "overlap.csv", index=False)
    return unchanged, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", default="out_florida")
    ap.add_argument("--unchanged-tol", type=float, default=0.015, help="max symmetric-difference area / district area")
    a = ap.parse_args()
    unchanged, _ = compute_overlap(a.old, a.new, a.out, a.unchanged_tol)
    print("unchanged districts:", unchanged)


if __name__ == "__main__":
    main()
