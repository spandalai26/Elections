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
    return {
        "seats": seats(d),
        "statewide_d_share": round(statewide_d_share(d), 4),
        "efficiency_gap": round(efficiency_gap(d), 4),
        "mean_median": round(mean_median(d), 4),
        "competitive_seats": competitive(d, competitive_pts),
    }
