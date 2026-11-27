"""Florida 2026 counterfactual from the DOS election-night county file + 2024 precinct files.

python run_florida.py --enight data/raw/20261103_ElecResultsFL.txt --pct2024 data/raw/pct2024 [--sims 500]

Old map: 2024 precinct pieces (precinct × 2022-plan district, read from each precinct's 2024 House race),
projected to 2026 with county swing. New map: 2026 House county × district pieces as reported.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from flcf import fl_files as ff, metrics as mx, reaggregate as ra
from flcf.countyswing import CountySwing, _logit, _sigmoid

log = logging.getLogger("flcf")

UNCONTESTED_2024 = {20: ["BRO", "PAL"]}   # old FL-20: no House race on 2024 ballot; precincts in these counties
UNCONTESTED_2026 = {10: "ORA"}            # new FL-10: no House race on 2026 ballot; lies in this county
PROXY_RACES = {"senate": "USS", "governor": "GOV"}


# ---------- 2024 baseline: precinct × old-district pieces ----------

def _extract_house_district(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["district"] = pd.to_numeric(out["district"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    bad = out["district"].isna()
    if bad.any():
        log.warning("dropping %d House rows with missing/non-numeric district", int(bad.sum()))
        out = out[~bad]
    out["district"] = out["district"].astype(int)
    return out


def old_district_weights(pct: pd.DataFrame) -> pd.DataFrame:
    """Share of each precinct in each 2022-plan district, from 2024 House ballots cast there."""
    h = _extract_house_district(pct[pct["contest"] == ff.HOUSE_CONTEST])
    w = h.groupby(["county_code", "precinct", "district"])["votes"].sum().reset_index()
    tot = w.groupby(["county_code", "precinct"])["votes"].transform("sum")
    w = w[tot > 0].copy()
    w["w"] = w["votes"] / tot[tot > 0]
    w = w.drop(columns="votes")

    pres_p = pct[pct["contest_code"] == ff.PRES_CODE].groupby(["county_code", "precinct"])["votes"].sum()
    have = set(map(tuple, w[["county_code", "precinct"]].to_numpy()))
    orphans = pres_p[[i not in have and pres_p[i] > 0 for i in pres_p.index]].reset_index()
    for dist, counties in UNCONTESTED_2024.items():
        sel = orphans[orphans["county_code"].isin(counties)]
        w = pd.concat([w, sel[["county_code", "precinct"]].assign(district=dist, w=1.0)])
        orphans = orphans[~orphans.index.isin(sel.index)]
    if len(orphans):
        log.warning("%d precincts with %d votes have no old district; dropped", len(orphans), orphans["votes"].sum())
    return w.reset_index(drop=True)


def pieces_from(precinct_votes: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    p = weights.merge(precinct_votes.reset_index(), on=["county_code", "precinct"], how="inner")
    p["D"] *= p["w"]
    p["R"] *= p["w"]
    return p[["county_code", "precinct", "district", "D", "R"]]


def house_2024_pieces(pct: pd.DataFrame, weights: pd.DataFrame, pres_pieces: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """2024 House votes per piece; old uncontested districts imputed from presidential lean."""
    h = _extract_house_district(pct[pct["contest"] == ff.HOUSE_CONTEST])
    hp = ff.two_party(h, ["county_code", "precinct", "district"]).reset_index()
    contested = hp.merge(pres_pieces, on=["county_code", "precinct", "district"], suffixes=("", "_p"))
    gap = _logit(contested["D"].sum() / (contested["D"] + contested["R"]).sum()) - \
          _logit(contested["D_p"].sum() / (contested["D_p"] + contested["R_p"]).sum())
    ratio = (contested["D"] + contested["R"]).sum() / (contested["D_p"] + contested["R_p"]).sum()
    imp = pres_pieces[pres_pieces["district"].isin(UNCONTESTED_2024)].copy()
    tot = (imp["D"] + imp["R"]) * ratio
    s = _sigmoid(_logit(imp["D"] / (imp["D"] + imp["R"])) + gap)
    imp["D"], imp["R"] = tot * s, tot * (1 - s)
    meta = {"house_minus_pres_logit_gap_2024": round(float(gap), 4), "imputed_old_districts": list(UNCONTESTED_2024)}
    return pd.concat([hp, imp], ignore_index=True), meta


# ---------- 2026 targets ----------

def targets_2026(en: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict]:
    """County two-party targets for each vote set, plus reported House county × new-district pieces."""
    t = {name: ff.two_party(en[en["race_code"] == code], ["county_code"]) for name, code in PROXY_RACES.items()}
    usr = en[(en["race_code"] == "USR") & en["district"].notna()].copy()
    usr["district"] = usr["district"].astype(int)
    house_pieces = ff.two_party(usr, ["county_code", "district"]).reset_index()
    house_cty = house_pieces.groupby("county_code")[["D", "R"]].sum()

    # Counties holding an uncontested 2026 district: rebuild the full-county House total from the Senate
    # result, shifted by the statewide House−Senate gap measured in the other counties.
    sen = t["senate"]
    bad = list(UNCONTESTED_2026.values())
    if len(bad) != len(set(bad)):
        raise ValueError("residual imputation supports at most one uncontested district per county")
    ok = house_cty.index.difference(bad)
    gap = _logit(house_cty.loc[ok, "D"].sum() / house_cty.loc[ok].sum(axis=1).sum()) - \
          _logit(sen.loc[ok, "D"].sum() / sen.loc[ok].sum(axis=1).sum())
    ratio = house_cty.loc[ok].sum(axis=1).sum() / sen.loc[ok].sum(axis=1).sum()
    for c in bad:
        tot = sen.loc[c].sum() * ratio
        s = float(_sigmoid(_logit(sen.loc[c, "D"] / sen.loc[c].sum()) + gap))
        house_cty.loc[c] = [tot * s, tot * (1 - s)]
    t["house"] = house_cty

    # Residual piece for each uncontested new district = rebuilt county total − reported contested pieces
    for dist, c in UNCONTESTED_2026.items():
        house_pieces = house_pieces[~((house_pieces["county_code"] == c) & (house_pieces["district"] == dist))]
        rep = house_pieces[house_pieces["county_code"] == c][["D", "R"]].sum()
        res_d = float(house_cty.loc[c, "D"] - rep["D"])
        res_r = float(house_cty.loc[c, "R"] - rep["R"])
        if res_d < 0 or res_r < 0:
            log.warning("negative residual for uncontested (%s, FL-%d): D=%.1f R=%.1f; clipping to 0",
                        c, dist, res_d, res_r)
            res_d, res_r = max(res_d, 0.0), max(res_r, 0.0)
        house_pieces = pd.concat([house_pieces, pd.DataFrame(
            [{"county_code": c, "district": int(dist), "D": res_d, "R": res_r}])], ignore_index=True)
    meta = {"house_minus_senate_logit_gap_2026": round(float(gap), 4),
            "imputed_new_districts": {str(k): v for k, v in UNCONTESTED_2026.items()}}
    return t, house_pieces, meta


def new_map_proxy(house_pieces: pd.DataFrame, county_proxy: pd.DataFrame) -> pd.DataFrame:
    """New-map county × district pieces under a top-of-ticket proxy: impose each county's proxy total on its
    House pieces via one per-county log-odds shift and turnout scaling."""
    swing = CountySwing(house_pieces, county_proxy)
    return swing.piece_votes().groupby(["county_code", "district"], as_index=False)[["D", "R"]].sum()


def anchored_model(base: pd.DataFrame, county_target: pd.DataFrame, new_pieces: pd.DataFrame,
                   fixed: set[int]) -> tuple[CountySwing, list]:
    """County swing, but districts whose lines did not change are pinned to their actual 2026 result.

    For a fixed district d, the old-map pieces in county c must add up to the reported 2026 (c, d) piece.
    The rest of the county takes the remainder, so within-county swing is no longer forced to be uniform
    across an unchanged district line.
    """
    b = base[["county_code", "district", "D", "R"]].copy()
    new_pieces = new_pieces.assign(district=new_pieces["district"].astype(int))
    newp = new_pieces.groupby(["county_code", "district"])[["D", "R"]].sum()
    old_cells = set(map(tuple, b.loc[b["district"].isin(fixed), ["county_code", "district"]].to_numpy()))
    cells = [c for c in newp.index if c[1] in fixed and c in old_cells]
    skipped = [c for c in newp.index if c[1] in fixed and c not in old_cells]
    cellset = set(cells)
    b["group"] = [f"{c}|{d}" if (c, d) in cellset else c for c, d in zip(b["county_code"], b["district"])]
    tgt = county_target.copy()
    for c, d in cells:
        tgt.loc[f"{c}|{d}"] = newp.loc[(c, d)].to_numpy()
        tgt.loc[c] = tgt.loc[c] - newp.loc[(c, d)].to_numpy()
    present = set(b["group"])
    leftover = tgt[~tgt.index.isin(present)]
    if (leftover.abs().sum(axis=1) > 50).any():
        log.warning("remainder votes with no pieces: %s", leftover[leftover.abs().sum(axis=1) > 50].round(0).to_dict("index"))
    tgt = tgt[tgt.index.isin(present)]
    neg = (tgt < 0).any(axis=1)
    if neg.any():
        log.warning("negative anchored remainders clipped to 1.0: %s", tgt[neg].round(1).to_dict("index"))
    tgt = tgt.clip(lower=1.0)
    return CountySwing(b, tgt, group_col="group"), skipped


def main(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pct = ff.load_precinct_results(a.pct2024)
    en = ff.load_enight_county(a.enight)

    w = old_district_weights(pct)
    pres = ff.two_party(pct[pct["contest_code"] == ff.PRES_CODE], ["county_code", "precinct"])
    pres_pieces = pieces_from(pres, w)
    house24, meta24 = house_2024_pieces(pct, w, pres_pieces)
    targets, house_pieces_26, meta26 = targets_2026(en)

    # Backtest the within-county uniformity assumption on 2024 itself: project presidential precinct lean onto
    # 2024 county House totals and compare to actual 2024 House by old district.
    house24_cty = house24.groupby("county_code")[["D", "R"]].sum()
    bt = CountySwing(pres_pieces, house24_cty).point()
    actual24 = ra.summarize(house24.groupby("district")[["D", "R"]].sum())
    backtest = bt[["margin_pts"]].rename(columns={"margin_pts": "margin_pts_model"}).join(
        actual24[["margin_pts"]].rename(columns={"margin_pts": "margin_pts_actual"})
    )
    backtest["error_pts"] = backtest["margin_pts_model"] - backtest["margin_pts_actual"]
    backtest.round(2).to_csv(out / "backtest_2024.csv")
    log.info("backtest 2024: mean |error| %.2f pts, max %.2f", backtest["error_pts"].abs().mean(),
             backtest["error_pts"].abs().max())

    results, metrics, curves, mc_rows = {}, {}, [], []
    anchored_vote_sets = []
    for vs in ("house", "senate", "governor"):
        base = house24 if vs == "house" else pres_pieces
        model = CountySwing(base[["county_code", "district", "D", "R"]], targets[vs])
        old = model.point()
        new_p = house_pieces_26 if vs == "house" else new_map_proxy(house_pieces_26, targets[vs])
        new = ra.summarize(new_p.groupby("district")[["D", "R"]].sum())
        old_uniform = old
        if a.anchor and (vs == "house" or a.anchor_proxies):
            model, skipped = anchored_model(base, targets[vs], new_p, set(a.anchor))
            old = model.point()
            anchored_vote_sets.append(vs)
            if skipped:
                log.warning("%s: anchor cells with no old pieces: %s", vs, skipped)
        results[("old_2022_uniform", vs)] = old_uniform
        for plan, t in (("old_2022", old), ("new_2026", new)):
            results[(plan, vs)] = t
            metrics[f"{plan}/{vs}"] = mx.all_metrics(t, 5)
            c = mx.swing_curve(t, -20, 10)
            c["plan"], c["votes"] = plan, vs
            curves.append(c)
        for sd in a.mc_sd:
            mc = model.monte_carlo(a.sims, sd_cell=sd, sd_piece=sd / 2, seed=7)
            p_d = {int(k[1:]): round(float((mc[k] > 0.5).mean()), 3) for k in mc.columns if k.startswith("d")
                   and k[1:].isdigit()}
            mc_rows.append({"votes": vs, "sd_logit": sd, "mean_d_seats": round(mc["d_seats"].mean(), 2),
                            "p5": int(mc["d_seats"].quantile(.05)), "p95": int(mc["d_seats"].quantile(.95)),
                            "seat_dist": mc["d_seats"].value_counts().sort_index().to_dict(), "p_dem": p_d})

    rows = [t.assign(plan=p, votes=v).rename_axis("district").reset_index() for (p, v), t in results.items()]
    comp = pd.concat(rows, ignore_index=True)
    comp["district"] = comp["district"].astype(int)
    comp.round(4).to_csv(out / "district_comparison.csv", index=False)
    pd.concat(curves).to_csv(out / "swing_curve.csv", index=False)
    pd.DataFrame(mc_rows).to_json(out / "monte_carlo.json", orient="records", indent=2)
    metrics["_meta"] = {**meta24, **meta26, "anchored_districts": a.anchor, "anchored_vote_sets": anchored_vote_sets,
                        "backtest_mean_abs_error_pts": round(backtest["error_pts"].abs().mean(), 2),
                        "statewide_two_party_d_share_2026": {k: round(float(v["D"].sum() / v.sum().sum()), 4)
                                                             for k, v in targets.items()}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=int))
    for k, v in metrics.items():
        if k != "_meta":
            log.info("%-22s %2dD %2dR  EG %+.3f  MM %+.3f", k, v["seats"]["D"], v["seats"]["R"],
                     v["efficiency_gap"], v["mean_median"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--enight", required=True)
    ap.add_argument("--pct2024", required=True)
    ap.add_argument("--out", default="out_florida")
    ap.add_argument("--sims", type=int, default=300)
    ap.add_argument("--mc-sd", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--anchor", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6, 7, 27, 28],
                    help="districts with unchanged lines; pinned to actual 2026 House results (empty to disable)")
    ap.add_argument("--anchor-proxies", action="store_true",
                    help="also anchor Senate/Governor to House-derived proxy pieces (understates MC variance)")
    main(ap.parse_args())
