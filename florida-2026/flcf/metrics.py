"""Partisan fairness metrics on a district table with D, R, d_share columns."""
from __future__ import annotations

import numpy as np
import pandas as pd


def seats(d: pd.DataFrame) -> dict[str, int]:
    if d["d_share"].isna().any():
        raise ValueError("cannot count seats: district table contains NaN d_share")
    return {"D": int((d["d_share"] > 0.5).sum()), "R": int((d["d_share"] <= 0.5).sum())}


def efficiency_gap(d: pd.DataFrame) -> float:
    """(wasted R − wasted D) / total. Positive favors D. Wasted = losing votes + winner's surplus over 50%."""
    tot = d["D"] + d["R"]
    if tot.sum() <= 0:
        return float("nan")
    need = tot / 2
    d_win = d["D"] > d["R"]
    wasted_d = np.where(d_win, d["D"] - need, d["D"])
    wasted_r = np.where(d_win, d["R"], d["R"] - need)
    return float((wasted_r.sum() - wasted_d.sum()) / tot.sum())


def mean_median(d: pd.DataFrame) -> float:
    """Mean district D share minus median. Positive means the median seat sits right of the average (favors R)."""
    return float(d["d_share"].mean() - d["d_share"].median())


def statewide_d_share(d: pd.DataFrame) -> float:
    tot = (d["D"] + d["R"]).sum()
    return float(d["D"].sum() / tot) if tot > 0 else float("nan")


def competitive(d: pd.DataFrame, margin_pts: float) -> int:
    return int((d["margin_pts"].abs() < margin_pts).sum())


def competitiveness_breakdown(d: pd.DataFrame) -> dict[str, int]:
    """District counts across margin bands (margin_pts = (d_share - 0.5) * 200)."""
    m = d["margin_pts"]
    return {
        "within_2": int((m.abs() < 2.0).sum()),
        "within_5": int((m.abs() < 5.0).sum()),
        "within_10": int((m.abs() < 10.0).sum()),
        "safe_d": int((m >= 10.0).sum()),
        "safe_r": int((m <= -10.0).sum()),
        "leaning_d": int(((m >= 5.0) & (m < 10.0)).sum()),
        "leaning_r": int(((m <= -5.0) & (m > -10.0)).sum()),
    }


def electoral_exposure(d: pd.DataFrame) -> dict[str, int]:
    """Seats a party stands to lose under uniform statewide vote-share shifts (in share pts)."""
    cur_d = int((d["d_share"] > 0.5).sum())
    cur_r = len(d) - cur_d
    return {
        "d_lost_minus_2": max(0, cur_d - int(((d["d_share"] - 0.02) > 0.5).sum())),
        "d_lost_minus_3": max(0, cur_d - int(((d["d_share"] - 0.03) > 0.5).sum())),
        "d_lost_minus_5": max(0, cur_d - int(((d["d_share"] - 0.05) > 0.5).sum())),
        "r_lost_plus_2": max(0, cur_r - int(((d["d_share"] + 0.02) <= 0.5).sum())),
        "r_lost_plus_5": max(0, cur_r - int(((d["d_share"] + 0.05) <= 0.5).sum())),
    }


def majority_threshold(d: pd.DataFrame) -> dict[str, float]:
    """Statewide two-party vote share required for each party to win a majority of seats."""
    n = len(d)
    need = n // 2 + 1
    base = statewide_d_share(d)
    # District i flips D when statewide D share S > base + (0.5 - d_share_i)
    flip_d = np.sort(base + (0.5 - d["d_share"].to_numpy()))
    d_maj = float(flip_d[need - 1])
    # District i flips R when statewide R share (1 - S) > (1 - base) + (d_share_i - 0.5)
    flip_r = np.sort((1.0 - base) + (d["d_share"].to_numpy() - 0.5))
    r_maj = float(flip_r[need - 1])
    return {"d_majority_share": round(d_maj, 4), "r_majority_share": round(r_maj, 4)}


def responsiveness(d: pd.DataFrame, lo_share: float = 0.45, hi_share: float = 0.55) -> float:
    """Average seats changing hands per 1 percentage point of statewide vote share across [lo, hi]."""
    base = statewide_d_share(d)
    s_lo = int(((d["d_share"] + (lo_share - base)) > 0.5).sum())
    s_hi = int(((d["d_share"] + (hi_share - base)) > 0.5).sum())
    return round((s_hi - s_lo) / ((hi_share - lo_share) * 100.0), 2)


def compare_curves(old_d: pd.DataFrame, new_d: pd.DataFrame,
                   lo: float = 0.36, hi: float = 0.60, step: float = 0.001) -> dict:
    """Summarize old-vs-new seat differences across a statewide vote-share range."""
    grid = np.arange(lo, hi + step / 2, step)
    old_base = statewide_d_share(old_d)
    new_base = statewide_d_share(new_d)
    old_s = old_d["d_share"].to_numpy()[:, None] + (grid - old_base)[None, :]
    new_s = new_d["d_share"].to_numpy()[:, None] + (grid - new_base)[None, :]
    old_seats = (old_s > 0.5).sum(axis=0)
    new_seats = (new_s > 0.5).sum(axis=0)
    diff = old_seats - new_seats  # positive = GOP advantage under new map

    max_gop = int(diff.max())
    max_mask = diff == max_gop
    hi_side = grid >= 0.45
    cross_mask = hi_side & (new_seats > old_seats)
    crossover = round(float(grid[cross_mask][0]), 4) if cross_mask.any() else None
    max_dem_rev = int((new_seats[hi_side] - old_seats[hi_side]).max()) if hi_side.any() else 0

    return {
        "max_gop_advantage": max_gop,
        "max_gop_range": [round(float(grid[max_mask][0]), 4), round(float(grid[max_mask][-1]), 4)],
        "crossover_d_share": crossover,
        "max_dem_reversal": max(0, max_dem_rev),
    }


def swing_curve(d: pd.DataFrame, lo: float, hi: float, step: float = 0.5) -> pd.DataFrame:
    """Uniform swing: shift every district's D share by Δ points, count D seats."""
    rows = []
    base = statewide_d_share(d)
    for delta in np.arange(lo, hi + step / 2, step):
        s = d["d_share"] + delta / 100
        rows.append({"swing_pts": round(float(delta), 2),
                     "statewide_d_share": round(base + delta / 100, 4),
                     "d_seats": int((s > 0.5).sum())})
    return pd.DataFrame(rows)


def all_metrics(d: pd.DataFrame, competitive_pts: float) -> dict:
    maj = majority_threshold(d)
    return {
        "seats": seats(d),
        "statewide_d_share": round(statewide_d_share(d), 4),
        "efficiency_gap": round(efficiency_gap(d), 4),
        "mean_median": round(mean_median(d), 4),
        "competitive_seats": competitive(d, competitive_pts),
        "competitiveness": competitiveness_breakdown(d),
        "exposure": electoral_exposure(d),
        "majority_d_share": maj["d_majority_share"],
        "majority_r_share": maj["r_majority_share"],
        "responsiveness_45_55": responsiveness(d, 0.45, 0.55),
    }
