"""Build Story 05 ("Inside New Jersey's 564 Towns") statistical models, GeoJSON, and web JSON.

Reads ``data/processed/nj_municipal_2020_2026.csv`` (built by ``src.municipal_data``)
and ``data/raw/geo/nj_munis_njgin.geojson``, fits vote-weighted WLS regressions with
HC1 heteroskedasticity-robust standard errors and VIF collinearity diagnostics,
summarizes demographic/commuter/tax/utility groups, spotlights the four statewide
ticket-splitting clusters and intra-county splits, and writes:
- ``data/processed/municipal_regression_summary.csv``
- ``outputs/nj_municipal_2026.geojson`` & ``docs/data/nj_munis.geojson``
- ``docs/data/municipal_story_data.json``

Run: uv run python -m src.municipal_story
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.municipal_data import NJ_MUNIS_GEOJSON, OUT_PANEL_CSV

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
DOCS_DATA = ROOT / "docs" / "data"

OUT_REG_SUMMARY_CSV = PROCESSED / "municipal_regression_summary.csv"
OUT_GEOJSON = OUTPUTS / "nj_municipal_2026.geojson"
OUT_WEB_GEOJSON = DOCS_DATA / "nj_munis.geojson"
OUT_WEB_JSON = DOCS_DATA / "municipal_story_data.json"

PREDICTOR_LABELS: dict[str, tuple[str, str]] = {
    "hispanic_pct": ("% Hispanic", "Demographics"),
    "asian_pct": ("% Asian (non-Hisp.)", "Demographics"),
    "black_pct": ("% Black (non-Hisp.)", "Demographics"),
    "college_pct": ("% College Degree (BA+)", "Socioeconomic"),
    "income_10k": ("Median Income ($10k)", "Socioeconomic"),
    "out_of_state_commute_pct": ("% Out-of-State Commuters", "Commuting"),
    "median_age": ("Median Age (years)", "Demographics"),
    "effective_tax_rate_2025": ("2025 Effective Tax Rate", "Pocketbook"),
    "is_jcpl": ("JCP&L Territory (vs. PSE&G)", "Utilities"),
    "is_ace": ("ACE Territory (vs. PSE&G)", "Utilities"),
    "is_reco": ("RECO Territory (vs. PSE&G)", "Utilities"),
    "is_lakewood_corridor": ("Ocean Vaad Corridor (4 towns)", "Local Split"),
    "is_nj05_bergen": ("Bergen NJ-05 Towns", "Local Split"),
    "is_monmouth_nj06_shore": ("Monmouth NJ-06 Shore Split", "Local Split"),
    "is_essex_nj11_affluent": ("Essex NJ-11 Suburbs", "Local Split"),
    "turnout_change_25_to_26": ("2025→2026 Turnout Δ (pts)", "Turnout"),
    "vbm_26_share_pct": ("2026 Mail-In Ballot Share (%)", "Turnout"),
}

CORE_PREDICTORS: tuple[str, ...] = (
    "hispanic_pct",
    "asian_pct",
    "black_pct",
    "college_pct",
    "income_10k",
    "out_of_state_commute_pct",
    "median_age",
    "effective_tax_rate_2025",
    "is_jcpl",
    "is_ace",
    "is_reco",
)

SPLIT_CONTROLS: tuple[str, ...] = (
    "is_lakewood_corridor",
    "is_nj05_bergen",
    "is_monmouth_nj06_shore",
    "is_essex_nj11_affluent",
)


def _r(val: Any, digits: int = 2) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def _as_int(val: Any) -> int:
    return int(val)


def _as_float(val: Any) -> float:
    return float(val)


def _two_sided_p_normal(t_abs: float) -> float:
    """Two-sided p-value using normal tail (accurate to 4+ decimals for df > 500)."""
    return math.erfc(abs(t_abs) / math.sqrt(2.0))


def _weighted_corr(
    x: pd.Series[Any], y: pd.Series[Any], w: pd.Series[Any]
) -> dict[str, float]:
    mask = x.notna() & y.notna() & w.notna() & (w > 0)
    xv = x[mask].to_numpy(dtype=float)
    yv = y[mask].to_numpy(dtype=float)
    wv = w[mask].to_numpy(dtype=float)
    mx = float(np.average(xv, weights=wv))
    my = float(np.average(yv, weights=wv))
    cov = float(np.average((xv - mx) * (yv - my), weights=wv))
    vx = float(np.average((xv - mx) ** 2, weights=wv))
    vy = float(np.average((yv - my) ** 2, weights=wv))
    r = cov / math.sqrt(vx * vy)
    slope = cov / vx
    intercept = my - slope * mx
    return {
        "n": int(mask.sum()),
        "r": round(r, 3),
        "r2": round(r * r, 3),
        "slope": round(slope, 3),
        "intercept": round(intercept, 2),
    }


def compute_vifs(df: pd.DataFrame, xcols: tuple[str, ...]) -> dict[str, float]:
    """Compute Variance Inflation Factors (VIF) for regression predictors."""
    sub = df[list(xcols)].dropna()
    x_arr = sub.to_numpy(dtype=float)
    x_std = (x_arr - x_arr.mean(axis=0)) / x_arr.std(axis=0)
    corr = np.corrcoef(x_std, rowvar=False)
    inv = np.linalg.inv(corr)
    return {col: round(float(inv[i, i]), 2) for i, col in enumerate(xcols)}


def fit_wls_hc1(
    df: pd.DataFrame,
    model_key: str,
    model_label: str,
    ycol: str,
    xcols: tuple[str, ...],
    wcol: str = "sen26_total",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit vote-weighted WLS with HC1 heteroskedasticity-robust SEs and standardized betas."""
    cols = [ycol, *xcols, wcol]
    d = df[cols].dropna().copy()
    d = d[d[wcol] > 0]

    w = d[wcol].to_numpy(dtype=float)
    w = w / float(np.mean(w))
    y = d[ycol].to_numpy(dtype=float)
    x_raw = d[list(xcols)].to_numpy(dtype=float)
    n, k = x_raw.shape
    x_mat = np.column_stack([np.ones(n), x_raw])

    sw = np.sqrt(w)
    xw = x_mat * sw[:, None]
    yw = y * sw
    beta = np.linalg.lstsq(xw, yw, rcond=None)[0]
    resid = y - x_mat @ beta

    y_bar = float(np.average(y, weights=w))
    tss = float(np.sum(w * (y - y_bar) ** 2))
    rss = float(np.sum(w * resid**2))
    r2 = 1.0 - rss / tss
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
    sd_y = math.sqrt(tss / float(np.sum(w)))

    # HC1 robust covariance for WLS: (X'WX)^-1 [sum_i (w_i e_i)^2 x_i x_i'] (X'WX)^-1
    xtwx_inv = np.linalg.inv(xw.T @ xw)
    u = w * resid
    meat = (x_mat * u[:, None]).T @ (x_mat * u[:, None])
    cov = (n / (n - k - 1)) * (xtwx_inv @ meat @ xtwx_inv)
    se = np.sqrt(np.diag(cov))
    tstats = beta / se

    terms_payload: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for i, name in enumerate(("intercept", *xcols)):
        b_val = float(beta[i])
        se_val = float(se[i])
        t_val = float(tstats[i])
        p_val = _two_sided_p_normal(abs(t_val))
        if i == 0:
            pts_per_sd: float | None = None
            std_beta: float | None = None
            label, group = "Intercept", "Baseline"
        else:
            x_col = x_raw[:, i - 1]
            mx = float(np.average(x_col, weights=w))
            sd_x = math.sqrt(float(np.average((x_col - mx) ** 2, weights=w)))
            pts_per_sd = b_val * sd_x
            std_beta = pts_per_sd / sd_y
            label, group = PREDICTOR_LABELS.get(name, (name, "Other"))

        rec: dict[str, Any] = {
            "term": name,
            "label": label,
            "group": group,
            "coef": round(b_val, 4),
            "se_hc1": round(se_val, 4),
            "t_stat": round(t_val, 2),
            "p_value": round(p_val, 5),
            "sig": p_val < 0.05,
            "pts_per_sd": _r(pts_per_sd, 2),
            "std_beta": _r(std_beta, 3),
        }
        if i > 0:
            terms_payload.append(rec)
        csv_rows.append(
            {
                "model_key": model_key,
                "model_label": model_label,
                "outcome": ycol,
                "n": n,
                "r2": round(r2, 4),
                "adj_r2": round(adj_r2, 4),
                **rec,
            }
        )

    model_summary: dict[str, Any] = {
        "key": model_key,
        "label": model_label,
        "outcome": ycol,
        "weight": wcol,
        "n": n,
        "r2": round(r2, 3),
        "adj_r2": round(adj_r2, 3),
        "intercept": round(float(beta[0]), 2),
        "terms": terms_payload,
    }
    return model_summary, csv_rows


def _add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["income_10k"] = out["median_income"] / 10_000.0
    out["tax_bill_1k"] = out["avg_tax_bill_2025"] / 1_000.0
    out["is_jcpl"] = (out["electric_utility"] == "JCP&L").astype(float)
    out["is_ace"] = (out["electric_utility"] == "ACE").astype(float)
    out["is_reco"] = (out["electric_utility"] == "RECO").astype(float)
    out["is_lakewood_corridor"] = (
        (out["county"] == "OCEAN")
        & (out["mun_short"].isin(["Lakewood", "Jackson", "Toms River", "Manchester"]))
    ).astype(float)
    out["is_nj05_bergen"] = (
        (out["county"] == "BERGEN") & (out["cds_2026"].str.contains("NJ-05", na=False))
    ).astype(float)
    out["is_monmouth_nj06_shore"] = (
        (out["county"] == "MONMOUTH")
        & (
            out["mun_short"].isin(
                [
                    "Deal",
                    "Allenhurst",
                    "West Long Branch",
                    "Long Branch City",
                    "Loch Arbour",
                ]
            )
        )
    ).astype(float)
    out["is_essex_nj11_affluent"] = (
        (out["county"] == "ESSEX")
        & (
            out["mun_short"].isin(
                ["Millburn", "Livingston", "North Caldwell", "Essex Fells", "Roseland"]
            )
        )
    ).astype(float)
    return out


def _summarize_bucket(
    df: pd.DataFrame, mask: pd.Series[bool], label: str
) -> dict[str, Any]:
    sub = df[mask].copy()
    w = sub["sen26_total"]
    w_tot = int(w.sum())

    def _wavg(
        col: str, subset: pd.DataFrame = sub, wcol: str = "sen26_total"
    ) -> float | None:
        m = subset[col].notna() & (subset[wcol] > 0)
        if not m.any():
            return None
        return round(
            float(np.average(subset.loc[m, col], weights=subset.loc[m, wcol])), 2
        )

    sub_h = sub[sub["house26_contested"] & (sub["house26_total"] > 0)]
    return {
        "label": label,
        "n_towns": len(sub),
        "votes26": w_tot,
        "share_votes_pct": round(w_tot / int(df["sen26_total"].sum()) * 100.0, 1),
        "pres24": _wavg("pres24_margin"),
        "gov25": _wavg("gov25_margin"),
        "sen26": _wavg("sen26_margin"),
        "sw20_24": _wavg("swing_pres20_to_pres24"),
        "sw24_25": _wavg("swing_pres24_to_gov25"),
        "sw25_26_sen": _wavg("swing_gov25_to_sen26"),
        "sw25_26_hse": _wavg("swing_gov25_to_house26", sub_h, "house26_total"),
        "sw20_26_sen": _wavg("swing_sen20_to_sen26"),
        "etr": _wavg("effective_tax_rate_2025"),
        "tax_bill": _wavg("avg_tax_bill_2025"),
    }


def build_geojson_564(df: pd.DataFrame) -> dict[str, Any]:
    """Build compact 564-municipality GeoJSON (Pine Valley dissolved into Pine Hill)."""
    raw = json.loads(NJ_MUNIS_GEOJSON.read_text(encoding="utf-8"))
    by_code = df.set_index("mun_code")

    pine_valley_geom: dict[str, Any] | None = None
    kept_feats: list[dict[str, Any]] = []
    for feat in raw["features"]:
        code = str(feat["properties"]["MUN_CODE"]).zfill(4)
        if code == "0429":
            pine_valley_geom = feat["geometry"]
            continue
        kept_feats.append(feat)

    features: list[dict[str, Any]] = []
    for feat in kept_feats:
        code = str(feat["properties"]["MUN_CODE"]).zfill(4)
        geom = feat["geometry"]
        if code == "0428" and pine_valley_geom is not None:
            ph_polys = (
                [geom["coordinates"]]
                if geom["type"] == "Polygon"
                else list(geom["coordinates"])
            )
            pv_polys = (
                [pine_valley_geom["coordinates"]]
                if pine_valley_geom["type"] == "Polygon"
                else list(pine_valley_geom["coordinates"])
            )
            geom = {"type": "MultiPolygon", "coordinates": ph_polys + pv_polys}

        r = by_code.loc[code]
        features.append(
            {
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "c": code,
                    "n": str(r["mun_short"]),
                    "co": str(r["county"]).title(),
                    "ak": str(r["archetype_key"]),
                    "u": str(r["electric_utility"]),
                    "cd": str(r["cds_2026"]),
                    "v26": _as_int(r["sen26_total"]),
                    "p24": _r(r["pres24_margin"]),
                    "g25": _r(r["gov25_margin"]),
                    "s26": _r(r["sen26_margin"]),
                    "h26": _r(r["house26_margin"]),
                    "gap": _r(r["sen_minus_house_2026"]),
                    "sw24": _r(r["swing_pres20_to_pres24"]),
                    "sw1": _r(r["swing_pres24_to_gov25"]),
                    "sw2": _r(r["swing_gov25_to_sen26"]),
                    "sw2h": _r(r["swing_gov25_to_house26"]),
                    "sw20": _r(r["swing_sen20_to_sen26"]),
                    "hisp": _r(r["hispanic_pct"], 1),
                    "asn": _r(r["asian_pct"], 1),
                    "col": _r(r["college_pct"], 1),
                    "inc": _r(r["median_income"], 0),
                    "etr": _r(r["effective_tax_rate_2025"], 2),
                    "tax": _r(r["avg_tax_bill_2025"], 0),
                    "t26": _r(r["turnout_26_pct"], 1),
                    "vbm": _r(r["vbm_26_share_pct"], 1),
                },
            }
        )

    features.sort(key=lambda f: str(f["properties"]["c"]))
    if len(features) != 564:
        raise ValueError(f"Expected 564 GeoJSON features, got {len(features)}")
    return {"type": "FeatureCollection", "features": features}


def build_all() -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Run all Story 05 models and build outputs."""
    df_raw = pd.read_csv(
        OUT_PANEL_CSV,
        dtype={"mun_code": str, "geoid": str, "county_fips": str},
    )
    if len(df_raw) != 564:
        raise ValueError(f"Expected 564 rows in {OUT_PANEL_CSV}, got {len(df_raw)}")
    df = _add_model_features(df_raw)

    # Fit 6 models (5 core election swing models + 1 Stage 2 turnout check)
    cont_df = df[df["house26_contested"]].copy()
    models_specs: list[tuple[str, str, pd.DataFrame, str, tuple[str, ...], str]] = [
        (
            "trump_20_24",
            "2020→2024 President (Trump Shift)",
            df,
            "swing_pres20_to_pres24",
            CORE_PREDICTORS,
            "sen26_total",
        ),
        (
            "stage1_24_25",
            "Act I: 2024→2025 Governor Snapback",
            df,
            "swing_pres24_to_gov25",
            CORE_PREDICTORS,
            "sen26_total",
        ),
        (
            "stage2_sen_25_26",
            "Act II: 2025→2026 Senate Surge (with Split Controls)",
            df,
            "swing_gov25_to_sen26",
            (*CORE_PREDICTORS, *SPLIT_CONTROLS),
            "sen26_total",
        ),
        (
            "stage2_hse_25_26",
            "Act II Clean: 2025→2026 Contested House Wave",
            cont_df,
            "swing_gov25_to_house26",
            CORE_PREDICTORS,
            "house26_total",
        ),
        (
            "booker_20_26",
            "Same-Candidate: 2020→2026 Booker vs. Booker",
            df,
            "swing_sen20_to_sen26",
            (*CORE_PREDICTORS, *SPLIT_CONTROLS),
            "sen26_total",
        ),
        (
            "stage2_hse_turnout",
            "Act II House + Turnout & Mail-In Controls",
            cont_df,
            "swing_gov25_to_house26",
            (*CORE_PREDICTORS, "turnout_change_25_to_26", "vbm_26_share_pct"),
            "house26_total",
        ),
    ]

    models_payload: dict[str, dict[str, Any]] = {}
    all_csv_rows: list[dict[str, Any]] = []
    for key, label, sub_df, ycol, xcols, wcol in models_specs:
        summary, rows = fit_wls_hc1(sub_df, key, label, ycol, xcols, wcol)
        models_payload[key] = summary
        all_csv_rows.extend(rows)

    reg_summary_df = pd.DataFrame(all_csv_rows)
    vifs = compute_vifs(df, CORE_PREDICTORS)

    # 564-town rubber-band & cross-stage correlations
    ex_lk = df[df["mun_code"] != "1515"]
    correlations = {
        "stage1_vs_2024": _weighted_corr(
            df["swing_pres20_to_pres24"], df["swing_pres24_to_gov25"], df["sen26_total"]
        ),
        "stage2_sen_vs_2024": _weighted_corr(
            df["swing_pres20_to_pres24"], df["swing_gov25_to_sen26"], df["sen26_total"]
        ),
        "stage2_sen_vs_2024_ex_lakewood": _weighted_corr(
            ex_lk["swing_pres20_to_pres24"],
            ex_lk["swing_gov25_to_sen26"],
            ex_lk["sen26_total"],
        ),
        "stage2_hse_vs_2024": _weighted_corr(
            cont_df["swing_pres20_to_pres24"],
            cont_df["swing_gov25_to_house26"],
            cont_df["house26_total"],
        ),
        "stage1_vs_stage2_sen": _weighted_corr(
            df["swing_pres24_to_gov25"], df["swing_gov25_to_sen26"], df["sen26_total"]
        ),
        "stage1_vs_stage2_hse": _weighted_corr(
            cont_df["swing_pres24_to_gov25"],
            cont_df["swing_gov25_to_house26"],
            cont_df["house26_total"],
        ),
        "hisp_vs_stage1": _weighted_corr(
            df["hispanic_pct"], df["swing_pres24_to_gov25"], df["sen26_total"]
        ),
        "asian_vs_stage1": _weighted_corr(
            df["asian_pct"], df["swing_pres24_to_gov25"], df["sen26_total"]
        ),
        "etr_vs_stage1": _weighted_corr(
            df["effective_tax_rate_2025"],
            df["swing_pres24_to_gov25"],
            df["sen26_total"],
        ),
        "etr_vs_stage2_hse": _weighted_corr(
            cont_df["effective_tax_rate_2025"],
            cont_df["swing_gov25_to_house26"],
            cont_df["house26_total"],
        ),
    }

    # Demographic, Tax & Utility bucket breakdowns
    hispanic_bands = [
        _summarize_bucket(df, df["hispanic_pct"] < 10, "<10% Hispanic"),
        _summarize_bucket(
            df,
            (df["hispanic_pct"] >= 10) & (df["hispanic_pct"] < 25),
            "10–25% Hispanic",
        ),
        _summarize_bucket(
            df,
            (df["hispanic_pct"] >= 25) & (df["hispanic_pct"] < 50),
            "25–50% Hispanic",
        ),
        _summarize_bucket(df, df["hispanic_pct"] >= 50, "50%+ Hispanic"),
    ]
    asian_bands = [
        _summarize_bucket(df, df["asian_pct"] < 5, "<5% Asian"),
        _summarize_bucket(
            df, (df["asian_pct"] >= 5) & (df["asian_pct"] < 15), "5–15% Asian"
        ),
        _summarize_bucket(
            df, (df["asian_pct"] >= 15) & (df["asian_pct"] < 30), "15–30% Asian"
        ),
        _summarize_bucket(df, df["asian_pct"] >= 30, "30%+ Asian"),
    ]
    college_bands = [
        _summarize_bucket(df, df["college_pct"] < 25, "<25% College"),
        _summarize_bucket(
            df, (df["college_pct"] >= 25) & (df["college_pct"] < 40), "25–40% College"
        ),
        _summarize_bucket(
            df, (df["college_pct"] >= 40) & (df["college_pct"] < 60), "40–60% College"
        ),
        _summarize_bucket(df, df["college_pct"] >= 60, "60%+ College"),
    ]
    etr_q = pd.qcut(
        df["effective_tax_rate_2025"], 4, labels=["Q1 Lowest", "Q2", "Q3", "Q4 Highest"]
    )
    tax_quartiles = [
        _summarize_bucket(df, etr_q == q, f"{q} Tax Rate")
        for q in ("Q1 Lowest", "Q2", "Q3", "Q4 Highest")
    ]
    utilities = [
        _summarize_bucket(df, df["electric_utility"] == u, u)
        for u in ("PSE&G", "JCP&L", "ACE", "RECO", "Municipal")
    ]

    # Statewide ticket-splitting clusters (from all 548 contested towns with >= 200 votes)
    split_pool = cont_df[cont_df["sen26_total"] >= 200].copy()

    def _pack_split(r: pd.Series[Any]) -> dict[str, Any]:
        return {
            "mun_code": str(r["mun_code"]),
            "town": str(r["mun_short"]),
            "county": str(r["county"]).title(),
            "cd": str(r["cds_2026"]),
            "votes": _as_int(r["sen26_total"]),
            "sen26": _r(r["sen26_margin"]),
            "hse26": _r(r["house26_margin"]),
            "gap": _r(r["sen_minus_house_2026"]),
        }

    top_pro_booker = [
        _pack_split(r)
        for _, r in split_pool.nlargest(10, "sen_minus_house_2026").iterrows()
    ]
    top_pro_house = [
        _pack_split(r)
        for _, r in split_pool.nsmallest(10, "sen_minus_house_2026").iterrows()
    ]

    split_clusters = [
        {
            "key": "ocean_vaad",
            "title": "Ocean Vaad Corridor (NJ-04)",
            "direction": "Booker >> House Dem",
            "color": "#5b2c91",
            "headline": "+84.1 pts in Lakewood",
            "summary": "Lakewood Vaad bipartisan slate backed Booker alongside GOP Rep. Chris Smith across Lakewood (+84.1), Jackson (+19.8), Manchester (+13.7), and Toms River (+9.3).",
            "towns": [
                _pack_split(r)
                for _, r in split_pool[
                    (split_pool["county"] == "OCEAN")
                    & (
                        split_pool["mun_short"].isin(
                            ["Lakewood", "Jackson", "Manchester", "Toms River"]
                        )
                    )
                ]
                .sort_values("sen_minus_house_2026", ascending=False)
                .iterrows()
            ],
        },
        {
            "key": "essex_nj11",
            "title": "Affluent Essex Suburbs (NJ-11)",
            "direction": "Booker >> House Dem",
            "color": "#1d5fa7",
            "headline": "+21.5 pts in Millburn",
            "summary": "Affluent suburban moderates in Millburn (+21.5), Livingston (+17.8), and North Caldwell (+13.5) backed incumbent Booker over progressive NJ-11 House nominee Analilia Mejia.",
            "towns": [
                _pack_split(r)
                for _, r in split_pool[
                    (split_pool["county"] == "ESSEX")
                    & (
                        split_pool["mun_short"].isin(
                            ["Millburn", "Livingston", "North Caldwell", "Essex Fells"]
                        )
                    )
                ]
                .sort_values("sen_minus_house_2026", ascending=False)
                .iterrows()
            ],
        },
        {
            "key": "bergen_nj05",
            "title": "Bergen Moderate Split (NJ-05)",
            "direction": "House Dem >> Booker",
            "color": "#0f766e",
            "headline": "−26.6 pts in Teaneck",
            "summary": "Moderate Rep. Josh Gottheimer outran Booker across Teaneck (−26.6), Englewood (−18.5), Tenafly (−17.5), Bergenfield (−15.7), Demarest (−15.1), and Alpine (−14.3).",
            "towns": [
                _pack_split(r)
                for _, r in split_pool[
                    (split_pool["county"] == "BERGEN")
                    & (
                        split_pool["mun_short"].isin(
                            [
                                "Teaneck",
                                "Englewood City",
                                "Tenafly",
                                "Bergenfield",
                                "Demarest",
                                "Alpine",
                            ]
                        )
                    )
                ]
                .sort_values("sen_minus_house_2026")
                .iterrows()
            ],
        },
        {
            "key": "monmouth_nj06",
            "title": "Monmouth Shore Home-Turf (NJ-06)",
            "direction": "House Dem >> Booker",
            "color": "#b45309",
            "headline": "−62.8 pts in Deal · −29.1 in W. Long Branch",
            "summary": "Longtime Long Branch Rep. Frank Pallone massively outran Booker along his Shore home turf and the Deal/Oakhurst Syrian-Jewish corridor: Deal (−62.8), Allenhurst (−35.6), West Long Branch (−29.1), and Long Branch (−20.0).",
            "towns": [
                _pack_split(r)
                for _, r in split_pool[
                    (split_pool["county"] == "MONMOUTH")
                    & (
                        split_pool["mun_short"].isin(
                            [
                                "Deal",
                                "West Long Branch",
                                "Allenhurst",
                                "Long Branch City",
                            ]
                        )
                    )
                ]
                .sort_values("sen_minus_house_2026")
                .iterrows()
            ],
        },
    ]

    # Intra-county spotlight (Middlesex: Hispanic working-class vs Asian tech suburbs vs Shore/working-class)
    mid_names = [
        "Perth Amboy City",
        "Carteret",
        "New Brunswick City",
        "Edison",
        "Piscataway",
        "Woodbridge",
        "South Brunswick",
        "Plainsboro",
        "Monroe",
        "Old Bridge",
    ]
    middlesex_spotlight = [
        {
            "town": str(r["mun_short"]),
            "hisp": _r(r["hispanic_pct"], 1),
            "asn": _r(r["asian_pct"], 1),
            "col": _r(r["college_pct"], 1),
            "inc": _r(r["median_income"], 0),
            "sw20_24": _r(r["swing_pres20_to_pres24"]),
            "sw24_25": _r(r["swing_pres24_to_gov25"]),
            "sw25_26": _r(r["swing_gov25_to_sen26"]),
            "sw20_26": _r(r["swing_sen20_to_sen26"]),
            "votes26": _as_int(r["sen26_total"]),
        }
        for _, r in df[
            (df["county"] == "MIDDLESEX") & (df["mun_short"].isin(mid_names))
        ]
        .sort_values("swing_pres24_to_gov25", ascending=False)
        .iterrows()
    ]

    # Compact 564-town payload for interactive scatter, search, and explorer table
    towns_payload = [
        {
            "c": str(r["mun_code"]),
            "n": str(r["mun_short"]),
            "co": str(r["county"]).title(),
            "ak": str(r["archetype_key"]),
            "al": str(r["archetype_label"]),
            "ac": str(r["archetype_color"]),
            "u": str(r["electric_utility"]),
            "cd": str(r["cds_2026"]),
            "pop": _as_int(r["pop_2024"]) if pd.notna(r["pop_2024"]) else 0,
            "v26": _as_int(r["sen26_total"]),
            "p20": _r(r["pres20_margin"]),
            "s20": _r(r["sen20_margin"]),
            "p24": _r(r["pres24_margin"]),
            "g25": _r(r["gov25_margin"]),
            "s26": _r(r["sen26_margin"]),
            "h26": _r(r["house26_margin"]),
            "gap": _r(r["sen_minus_house_2026"]),
            "sw24": _r(r["swing_pres20_to_pres24"]),
            "sw1": _r(r["swing_pres24_to_gov25"]),
            "sw2": _r(r["swing_gov25_to_sen26"]),
            "sw2h": _r(r["swing_gov25_to_house26"]),
            "sw20": _r(r["swing_sen20_to_sen26"]),
            "hisp": _r(r["hispanic_pct"], 1),
            "asn": _r(r["asian_pct"], 1),
            "blk": _r(r["black_pct"], 1),
            "wht": _r(r["white_pct"], 1),
            "col": _r(r["college_pct"], 1),
            "inc": _r(r["median_income"], 0),
            "comm": _r(r["out_of_state_commute_pct"], 1),
            "age": _r(r["median_age"], 1),
            "etr": _r(r["effective_tax_rate_2025"], 2),
            "tax": _r(r["avg_tax_bill_2025"], 0),
            "t25": _r(r["turnout_25_pct"], 1),
            "t26": _r(r["turnout_26_pct"], 1),
            "dt": _r(r["turnout_change_25_to_26"], 1),
            "vbm": _r(r["vbm_26_share_pct"], 1),
        }
        for _, r in df.sort_values("sen26_total", ascending=False).iterrows()
    ]

    # Count towns won by D in 2024 vs 2025 vs 2026
    d_won_24 = int((df["pres24_margin"] > 0).sum())
    d_won_25 = int((df["gov25_margin"] > 0).sum())
    d_won_26 = int((df["sen26_margin"] > 0).sum())
    d_swung_24_26 = int((df["swing_pres24_to_sen26"] > 0).sum())
    d_swung_25_26 = int((df["swing_gov25_to_sen26"] > 0).sum())

    payload: dict[str, Any] = {
        "meta": {
            "n_towns": len(df),
            "n_contested_house_towns": int(df["house26_contested"].sum()),
            "d_won_2024": d_won_24,
            "d_won_2025": d_won_25,
            "d_won_2026": d_won_26,
            "flipped_r_to_d_24_26": int(
                ((df["pres24_margin"] < 0) & (df["sen26_margin"] > 0)).sum()
            ),
            "towns_swung_d_24_26": d_swung_24_26,
            "towns_swung_d_25_26": d_swung_25_26,
            "vifs": vifs,
            "correlations": correlations,
        },
        "models": models_payload,
        "buckets": {
            "hispanic": hispanic_bands,
            "asian": asian_bands,
            "college": college_bands,
            "tax_rate": tax_quartiles,
            "utilities": utilities,
        },
        "split_clusters": split_clusters,
        "top_pro_booker": top_pro_booker,
        "top_pro_house": top_pro_house,
        "middlesex_spotlight": middlesex_spotlight,
        "towns": towns_payload,
    }

    geojson = build_geojson_564(df)
    return payload, reg_summary_df, geojson


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    payload, reg_summary_df, geojson = build_all()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    DOCS_DATA.mkdir(parents=True, exist_ok=True)

    reg_summary_df.to_csv(OUT_REG_SUMMARY_CSV, index=False)
    gj_text = json.dumps(geojson, separators=(",", ":"))
    OUT_GEOJSON.write_text(gj_text, encoding="utf-8")
    OUT_WEB_GEOJSON.write_text(gj_text, encoding="utf-8")
    OUT_WEB_JSON.write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )

    m = payload["meta"]
    logger.info(
        "wrote Story 05 outputs (%d towns, GeoJSON %d KB, web JSON %d KB)",
        m["n_towns"],
        OUT_WEB_GEOJSON.stat().st_size // 1024,
        OUT_WEB_JSON.stat().st_size // 1024,
    )
    logger.info(
        "Towns won by D: 2024=%d -> 2025=%d -> 2026=%d (%d flipped R->D; %d/564 swung D 24->26)",
        m["d_won_2024"],
        m["d_won_2025"],
        m["d_won_2026"],
        m["flipped_r_to_d_24_26"],
        m["towns_swung_d_24_26"],
    )
    for k, mod in payload["models"].items():
        logger.info(
            "Model %-18s n=%d R2=%.3f adjR2=%.3f", k, mod["n"], mod["r2"], mod["adj_r2"]
        )


if __name__ == "__main__":
    main()
