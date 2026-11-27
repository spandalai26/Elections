"""Disaggregate precinct votes to blocks, then roll up to any district plan."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_EPS = 0.002


def _logit(p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sigmoid(x):
    x = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x))


def two_party_wide(results: pd.DataFrame, contest: str, keep_district: bool = False) -> pd.DataFrame:
    """One row per precinct (per district for House) with D and R vote columns."""
    sub = results[results["contest"] == contest]
    idx = ["pkey", "district"] if keep_district else ["pkey"]
    wide = sub.pivot_table(index=idx, columns="party", values="votes", aggfunc="sum", fill_value=0)
    for p in ("D", "R"):
        if p not in wide:
            wide[p] = 0.0
    return wide[["D", "R"]].astype(float).reset_index()


def impute_uncontested_house(
    house: pd.DataFrame,
    proxy: pd.DataFrame,
    crosswalk: pd.DataFrame | None = None,
    bef_new: pd.Series | None = None,
) -> tuple[pd.DataFrame, list[int]]:
    """Fill House districts missing a major-party candidate (or absent from the ballot) using proxy votes.

    Imputed D share uses the proxy's precinct lean shifted by the statewide (House − proxy) log-odds gap
    measured in fully contested precincts. Imputed turnout scales proxy turnout by the contested House/proxy
    turnout ratio so one-party or off-ballot races are not underweighted.
    """
    by_dist = house.groupby("district")[["D", "R"]].sum()
    uncontested_set = set(int(d) for d in by_dist[(by_dist["D"] == 0) | (by_dist["R"] == 0)].index)
    if bef_new is not None:
        all_dists = set(int(d) for d in bef_new.dropna().unique())
        uncontested_set |= all_dists - set(int(d) for d in by_dist.index)
    uncontested = sorted(uncontested_set)
    if not uncontested:
        return house, []

    # Measure House−proxy gap and turnout ratio on precincts with only contested House rows (no double-counting).
    unc_pkeys = set(house.loc[house["district"].isin(uncontested), "pkey"])
    xw_unc = None
    if crosswalk is not None and bef_new is not None:
        xw_unc = crosswalk.join(bef_new.rename("district"), on="GEOID20")
        xw_unc = xw_unc[xw_unc["district"].isin(uncontested)]
        unc_pkeys |= set(xw_unc["pkey"])
    contested_h = (
        house[(~house["district"].isin(uncontested)) & (~house["pkey"].isin(unc_pkeys))]
        .groupby("pkey", as_index=False)[["D", "R"]]
        .sum()
    )
    m = contested_h.merge(proxy, on="pkey", suffixes=("", "_px"))
    h_tot = (m["D"] + m["R"]).sum()
    px_tot = (m["D_px"] + m["R_px"]).sum()
    if h_tot <= 0 or px_tot <= 0:
        raise ValueError("cannot impute uncontested House districts: no contested precinct overlap with proxy")
    gap = float(_logit(m["D"].sum() / h_tot) - _logit(m["D_px"].sum() / px_tot))
    ratio = float(h_tot / px_tot)
    log.info("imputing %d uncontested districts; House−proxy logit gap = %+.3f, turnout ratio = %.3f",
             len(uncontested), gap, ratio)

    kept = house[~house["district"].isin(uncontested)].copy()

    if xw_unc is not None:
        pd_share = xw_unc.groupby(["pkey", "district"], as_index=False)["share"].sum()
        imp = pd_share.merge(proxy[["pkey", "D", "R"]], on="pkey", how="inner")
        px_sum = (imp["D"] + imp["R"]).to_numpy()
        valid = px_sum > 0
        imp = imp.loc[valid].copy()
        px_sum = px_sum[valid]
        s = _sigmoid(_logit(imp["D"].to_numpy() / px_sum) + gap)
        tot = px_sum * imp["share"].to_numpy() * ratio
        imp["district"] = imp["district"].astype(int)
        imp["D"] = tot * s
        imp["R"] = tot * (1 - s)
        imp = imp[["pkey", "district", "D", "R"]]
    else:
        imp = house[house["district"].isin(uncontested)].copy()
        px = imp[["pkey"]].merge(proxy[["pkey", "D", "R"]], on="pkey", how="left")
        px_sum = (px["D"] + px["R"]).to_numpy()
        has_px = np.isfinite(px_sum) & (px_sum > 0)
        px_share = np.where(has_px, px["D"].to_numpy() / np.where(has_px, px_sum, 1.0), 0.5)
        s = _sigmoid(_logit(px_share) + gap)
        orig_tot = (imp["D"] + imp["R"]).to_numpy()
        tot = np.where(has_px, px_sum * ratio, orig_tot)
        imp["D"] = tot * s
        imp["R"] = tot * (1 - s)

    return pd.concat([kept, imp], ignore_index=True), uncontested


def to_blocks(precinct_votes: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Spread precinct D/R votes across blocks by crosswalk share."""
    agg = precinct_votes.groupby("pkey")[["D", "R"]].sum().reset_index()
    b = crosswalk.merge(agg, on="pkey", how="inner")
    b["D"] *= b["share"]
    b["R"] *= b["share"]
    return b.groupby("GEOID20")[["D", "R"]].sum()


def to_districts(block_votes: pd.DataFrame, bef: pd.Series) -> pd.DataFrame:
    """Roll block votes up to districts in a plan. Reports votes on blocks the BEF doesn't cover."""
    j = block_votes.join(bef.rename("district"), how="left")
    lost = j["district"].isna()
    if lost.any():
        log.warning("%.0f votes on %d blocks missing from BEF", j.loc[lost, ["D", "R"]].sum().sum(), lost.sum())
    d = j.dropna(subset=["district"]).groupby("district")[["D", "R"]].sum()
    d.index = d.index.astype(int)
    return summarize(d)


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    d = d[["D", "R"]].copy()
    tot = d["D"] + d["R"]
    d["d_share"] = np.where(tot > 0, d["D"] / tot, np.nan)
    d["margin_pts"] = (d["d_share"] - 0.5) * 200  # D minus R, in points
    d["winner"] = np.where(d["d_share"].isna(), None, np.where(d["d_share"] > 0.5, "D", "R"))
    return d.sort_index()


def validate(rebuilt_new: pd.DataFrame, reported_house: pd.DataFrame, tol_pts: float) -> pd.DataFrame:
    """Compare the new-map rebuild against reported district totals. Only meaningful for House votes."""
    rep = summarize(reported_house.groupby("district")[["D", "R"]].sum())
    v = rebuilt_new[["margin_pts"]].rename(columns={"margin_pts": "margin_pts_rebuilt"}).join(
        rep[["margin_pts"]].rename(columns={"margin_pts": "margin_pts_reported"}), how="outer"
    )
    v["gap_pts"] = (v["margin_pts_rebuilt"] - v["margin_pts_reported"]).abs()
    v["pass"] = v["gap_pts"] <= tol_pts
    return v
