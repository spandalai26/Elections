"""County-swing projection: 2026 county totals applied to a 2024 precinct baseline.

Each 2024 precinct piece (precinct × old district) keeps its 2024 partisan lean relative to its county.
The county's 2026 two-party result is imposed exactly by shifting every piece in the county by the same
log-odds amount, and turnout is scaled to the county's 2026 total. Pieces then sum to old districts.

Logit (not additive) shift keeps lopsided precincts inside [0, 1] and matches how swing behaves:
a 90% D precinct moves less in points than a 50% one under the same shift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flcf.reaggregate import summarize

EPS = 0.002


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(x):
    x = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x))


class CountySwing:
    """Precompute the piece table once, then project many times (point estimate + Monte Carlo)."""

    def __init__(self, pieces: pd.DataFrame, target: pd.DataFrame, group_col: str = "county_code"):
        """
        pieces: county_code, district, D, R  (2024 baseline votes for each precinct × old-district piece)
        target: index = group, columns D, R  (2026 two-party votes per group)
        group_col: the unit whose 2026 total is imposed. Default is the county; anchored runs pass a column
                   that splits a county into fixed county × district cells plus a remainder.
        """
        pieces = pieces[(pieces["D"] + pieces["R"]) > 0].reset_index(drop=True)
        if pieces.empty:
            raise ValueError("no baseline pieces with positive two-party votes")
        if group_col not in pieces:
            pieces = pieces.assign(**{group_col: pieces["county_code"]})
        missing = set(pieces[group_col]) ^ set(target.index)
        if missing:
            raise ValueError(f"group mismatch between baseline and target: {sorted(missing)[:10]}")
        self.pieces = pieces
        self.counties = pd.Index(sorted(target.index))
        self.cidx = self.counties.get_indexer(pieces[group_col])
        tgt = target.reindex(self.counties)[["D", "R"]].astype(float)
        if tgt.isna().any().any() or (tgt < 0).any().any():
            raise ValueError("target contains missing or negative vote totals")
        base_tot = np.bincount(self.cidx, weights=(pieces["D"] + pieces["R"]).to_numpy(), minlength=len(self.counties))
        self.turnout = (pieces["D"] + pieces["R"]).to_numpy() * ((tgt["D"] + tgt["R"]).to_numpy() / base_tot)[self.cidx]
        self.target_d = tgt["D"].to_numpy()
        self.base_logit = _logit((pieces["D"] / (pieces["D"] + pieces["R"])).to_numpy())
        self.cells = pd.factorize(pieces["county_code"] + "|" + pieces["district"].astype(str))[0]
        self.n_cells = int(self.cells.max()) + 1
        self.dist_ids = pd.Index(sorted(pieces["district"].unique()), name="district")
        self.didx = self.dist_ids.get_indexer(pieces["district"])

    def project(self, extra_logit: np.ndarray | None = None, iters: int = 60) -> np.ndarray:
        """D share per piece after imposing each county's 2026 D total. Bisection, vectorized over counties."""
        x = self.base_logit if extra_logit is None else self.base_logit + extra_logit
        lo = np.full(len(self.counties), -15.0)
        hi = np.full(len(self.counties), 15.0)
        for _ in range(iters):
            mid = (lo + hi) / 2
            d = np.bincount(self.cidx, weights=self.turnout * _sigmoid(x + mid[self.cidx]), minlength=len(lo))
            too_high = d > self.target_d
            hi = np.where(too_high, mid, hi)
            lo = np.where(too_high, lo, mid)
        return _sigmoid(x + ((lo + hi) / 2)[self.cidx])

    def districts(self, share: np.ndarray) -> pd.DataFrame:
        d_votes = np.bincount(self.didx, weights=self.turnout * share, minlength=len(self.dist_ids))
        r_votes = np.bincount(self.didx, weights=self.turnout * (1 - share), minlength=len(self.dist_ids))
        out = pd.DataFrame({"D": d_votes, "R": r_votes}, index=self.dist_ids)
        return summarize(out)

    def piece_votes(self, share: np.ndarray | None = None) -> pd.DataFrame:
        share = self.project() if share is None else share
        return self.pieces[["county_code", "district"]].assign(D=self.turnout * share, R=self.turnout * (1 - share))

    def point(self) -> pd.DataFrame:
        return self.districts(self.project())

    def monte_carlo(self, n: int, sd_cell: float, sd_piece: float, seed: int = 0) -> pd.DataFrame:
        """Within-county heterogeneity: random log-odds deviations at the county×district cell and piece level.

        County totals stay fixed in every draw, so noise only moves votes across district lines inside a county.
        Returns one row per draw: D seats and each district's D share.
        """
        rng = np.random.default_rng(seed)
        rows = []
        for _ in range(n):
            e = rng.normal(0, sd_cell, self.n_cells)[self.cells] + rng.normal(0, sd_piece, len(self.cells))
            t = self.districts(self.project(e))
            rows.append({"d_seats": int((t["winner"] == "D").sum()), **{f"d{k}": v for k, v in t["d_share"].items()}})
        return pd.DataFrame(rows)
