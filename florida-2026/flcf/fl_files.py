"""Parsers for Florida Division of Elections result files."""
from __future__ import annotations

import csv
import glob
from pathlib import Path

import pandas as pd

# DOS precinct-level file layout (no header row). See DOS "Precinct-Level Elections Data Definitions".
PCT_COLS = ["county_code", "county_name", "election_no", "date", "election_name", "precinct", "polling_place",
            "registered", "reg_rep", "reg_dem", "reg_other", "contest", "district", "contest_code",
            "candidate", "party", "cand_reg_no", "cand_code", "votes"]

PRES_CODE = "100000"
HOUSE_CONTEST = "Representative in Congress"


def load_precinct_results(folder: str | Path, pattern: str = "*_PctResults*.txt") -> pd.DataFrame:
    """All county precinct files in a folder. Recount files (`*_Recount.txt`) are skipped."""
    files = sorted(f for f in glob.glob(str(Path(folder) / pattern)) if "recount" not in Path(f).name.lower())
    if not files:
        raise FileNotFoundError(f"no files matching {pattern} in {folder}")
    df = pd.concat(
        (pd.read_csv(f, sep="\t", header=None, names=PCT_COLS, dtype=str, encoding="latin-1", quoting=csv.QUOTE_NONE)
         for f in files),
        ignore_index=True,
    )
    for c in ("county_code", "precinct", "contest", "district", "contest_code", "party"):
        df[c] = df[c].fillna("").str.strip()
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0)
    return df


def load_enight_county(path: str | Path) -> pd.DataFrame:
    """Election-night statewide file (tab-delimited, one row per county × race × candidate)."""
    df = pd.read_csv(path, sep="\t", dtype=str, encoding="latin-1", quoting=csv.QUOTE_NONE)
    df = df.rename(columns={"CountyCode": "county_code", "RaceCode": "race_code", "RaceName": "race_name",
                            "PartyCode": "party", "CanVotes": "votes", "CanNameLast": "candidate"})
    for c in ("county_code", "race_code", "race_name", "party", "candidate"):
        df[c] = df[c].fillna("").str.strip()
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0)
    df["district"] = pd.to_numeric(df["race_name"].str.extract(r"District (\d+)")[0], errors="coerce").astype("Int64")
    return df


def two_party(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """D and R vote columns grouped by `by`."""
    sub = df[df["party"].isin(["DEM", "REP"])]
    out = sub.pivot_table(index=by, columns="party", values="votes", aggfunc="sum", fill_value=0)
    out = out.reindex(columns=["DEM", "REP"], fill_value=0).rename(columns={"DEM": "D", "REP": "R"})
    return out.astype(float)
