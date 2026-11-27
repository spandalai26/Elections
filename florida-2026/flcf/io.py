"""Loaders that normalize raw inputs into the shapes the pipeline expects."""
from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd

log = logging.getLogger(__name__)

PARTY_MAP = {
    "DEM": "D", "DEMOCRAT": "D", "DEMOCRATIC": "D", "D": "D",
    "REP": "R", "REPUBLICAN": "R", "R": "R",
}


def precinct_key(county: pd.Series, precinct: pd.Series) -> pd.Series:
    """County + precinct ID, upper-cased and stripped, so results and polygons join cleanly."""
    return county.astype(str).str.strip().str.upper() + "|" + precinct.astype(str).str.strip().str.upper()


def load_results(path: str | Path) -> pd.DataFrame:
    """Long results: county, precinct, contest, party, votes[, district]. Keeps D and R only."""
    df = pd.read_csv(path, dtype={"precinct": str, "county": str})
    required = {"county", "precinct", "contest", "party", "votes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"results file missing columns: {sorted(missing)}")
    df["party"] = df["party"].astype(str).str.strip().str.upper().map(PARTY_MAP)
    dropped = df["party"].isna().sum()
    if dropped:
        log.info("dropping %d non-major-party rows", dropped)
    df = df.dropna(subset=["party"])
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0)
    df["pkey"] = precinct_key(df["county"], df["precinct"])
    if "district" in df.columns:
        df["district"] = pd.to_numeric(df["district"], errors="coerce").astype("Int64")
    return df


def load_bef(path: str | Path) -> pd.Series:
    """Block equivalency file → Series indexed by 15-digit GEOID20, value = district number.

    FL EDR BEFs are two-column text (block, district), with or without a header row.
    """
    df = pd.read_csv(path, sep=None, engine="python", header=None, dtype=str)
    df = df.iloc[:, :2].copy()
    df.columns = ["GEOID20", "district"]
    df["GEOID20"] = df["GEOID20"].fillna("").str.strip()
    df = df[df["GEOID20"].str.fullmatch(r"\d{15}")]
    df["district"] = pd.to_numeric(df["district"].fillna("").str.strip(), errors="coerce").astype("Int64")
    df = df[df["district"].notna() & (df["district"] > 0)]
    if df["GEOID20"].duplicated().any():
        log.warning("dropping %d duplicate GEOID20 rows in BEF %s", int(df["GEOID20"].duplicated().sum()), path)
        df = df.drop_duplicates("GEOID20", keep="first")
    return df.set_index("GEOID20")["district"]


def load_precincts(path: str | Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    gdf["pkey"] = precinct_key(gdf["county"], gdf["precinct"])
    if gdf["pkey"].duplicated().any():
        log.warning("dissolving %d duplicate precinct polygons", gdf["pkey"].duplicated().sum())
        gdf = gdf.dissolve(by="pkey", as_index=False)
    return gdf[["pkey", "geometry"]]


def load_blocks(path: str | Path, weight_col: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    gdf["GEOID20"] = gdf["GEOID20"].astype(str).str.zfill(15)
    gdf = gdf.rename(columns={weight_col: "weight"})
    gdf["weight"] = pd.to_numeric(gdf["weight"], errors="coerce").fillna(0)
    return gdf[["GEOID20", "weight", "geometry"]]
