"""Precinct → census block allocation weights."""
from __future__ import annotations

import logging

import geopandas as gpd
import pandas as pd

log = logging.getLogger(__name__)

EQUAL_AREA_CRS = "EPSG:3086"  # Florida GDL Albers


def build_crosswalk(precincts: gpd.GeoDataFrame, blocks: gpd.GeoDataFrame) -> pd.DataFrame:
    """Assign each block to one precinct and return per-block shares of that precinct's votes.

    Returns columns: pkey, GEOID20, share (shares sum to 1 within each precinct).
    Blocks are assigned by representative point (always inside the polygon, unlike a centroid).
    Blocks that fall in no precinct (coastline slivers, water) go to the nearest precinct.
    Precincts with zero total weight split votes evenly across their blocks.
    Precincts that receive no block at all get their nearest block.
    """
    precincts = precincts.to_crs(EQUAL_AREA_CRS).reset_index(drop=True)
    pts = blocks.to_crs(EQUAL_AREA_CRS).reset_index(drop=True).copy()
    pts["geometry"] = pts.geometry.representative_point()

    joined = gpd.sjoin(pts, precincts, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]  # overlap slivers: first match wins
    orphan = joined["pkey"].isna()
    if orphan.any():
        log.info("assigning %d unmatched blocks to nearest precinct", orphan.sum())
        near = gpd.sjoin_nearest(pts.loc[orphan[orphan].index], precincts, how="left")
        near = near[~near.index.duplicated(keep="first")]
        joined.loc[near.index, "pkey"] = near["pkey"]

    xw = joined[["pkey", "GEOID20", "weight"]].copy()

    empty = set(precincts["pkey"]) - set(xw["pkey"])
    if empty:
        log.warning("%d precincts contain no block point; using nearest block", len(empty))
        ppts = precincts[precincts["pkey"].isin(empty)].copy()
        ppts["geometry"] = ppts.geometry.representative_point()
        near = gpd.sjoin_nearest(ppts, pts[["GEOID20", "geometry"]], how="left")
        near = near.drop_duplicates("pkey")
        xw = pd.concat([xw, pd.DataFrame({"pkey": near["pkey"], "GEOID20": near["GEOID20"], "weight": 1.0})])

    totals = xw.groupby("pkey")["weight"].transform("sum")
    counts = xw.groupby("pkey")["weight"].transform("size")
    xw["share"] = (xw["weight"] / totals).where(totals > 0, 1.0 / counts)
    return xw[["pkey", "GEOID20", "share"]].reset_index(drop=True)


def unmatched_precincts(results: pd.DataFrame, crosswalk: pd.DataFrame,
                        contests: list[str] | None = None) -> pd.DataFrame:
    """Result rows whose precinct has no polygon. Their votes would silently vanish, so report them."""
    sub = results[results["contest"].isin(contests)] if contests is not None else results
    missing = sub[~sub["pkey"].isin(crosswalk["pkey"])]
    return missing.groupby(["county", "precinct"], as_index=False)["votes"].sum()
