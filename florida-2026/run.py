"""Run the full counterfactual: python run.py [--config config.yaml]"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml

from flcf import io, crosswalk as xw, reaggregate as ra, metrics as mx, mapviz

log = logging.getLogger("flcf")


def plan_overlap(blocks: gpd.GeoDataFrame, bef_old: pd.Series, bef_new: pd.Series) -> pd.DataFrame:
    """For each old district: the new district holding most of its population, and that share."""
    b = blocks[["GEOID20", "weight"]].set_index("GEOID20").join(bef_old.rename("old")).join(bef_new.rename("new"))
    b = b.dropna(subset=["old", "new"])
    g = b.groupby(["old", "new"])["weight"].sum().reset_index()
    g["pct"] = g["weight"] / g.groupby("old")["weight"].transform("sum")
    top = g.sort_values("pct", ascending=False).drop_duplicates("old").set_index("old")
    return pd.DataFrame({"main_successor": top["new"].astype(int), "pct_pop_kept": top["pct"].round(3)})


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    root = Path(cfg_path).resolve().parent
    p = {k: root / v for k, v in cfg["data"].items()}
    out = root / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)

    results = io.load_results(p["results_csv"])
    precincts = io.load_precincts(p["precincts"])
    blocks = io.load_blocks(p["blocks"], cfg["weight_column"])
    befs = {"old": io.load_bef(p["bef_old"]), "new": io.load_bef(p["bef_new"])}

    cross = xw.build_crosswalk(precincts, blocks)
    used_contests = [cfg["contests"]["house"], *cfg["contests"]["proxies"].values()]
    missing = xw.unmatched_precincts(results, cross, contests=used_contests)
    if len(missing):
        missing.to_csv(out / "unmatched_precincts.csv", index=False)
        log.warning("%d precincts have no polygon (%.0f votes across configured contests); see unmatched_precincts.csv",
                    len(missing), missing["votes"].sum())

    # Vote sets: House (imputed with governor proxy) plus each top-of-ticket proxy
    proxies = {name: ra.two_party_wide(results, contest) for name, contest in cfg["contests"]["proxies"].items()}
    house_raw = ra.two_party_wide(results, cfg["contests"]["house"], keep_district=True)
    impute_with = next(iter(proxies))
    house, imputed = ra.impute_uncontested_house(
        house_raw, proxies[impute_with], crosswalk=cross, bef_new=befs["new"]
    )
    vote_sets = {"house": house, **proxies}

    tables, metrics, curves = {}, {}, []
    for vs_name, votes in vote_sets.items():
        blk = ra.to_blocks(votes, cross)
        for plan, bef in befs.items():
            t = ra.to_districts(blk, bef)
            tables[(plan, vs_name)] = t
            metrics[f"{plan}/{vs_name}"] = mx.all_metrics(t, cfg["competitive_margin_pts"])
            c = mx.swing_curve(t, *cfg["swing_range"])
            c["plan"], c["votes"] = plan, vs_name
            curves.append(c)

    # Validation: rebuild raw (pre-imputation) contested House votes on the new map and compare to reported totals.
    # Imputed districts are excluded: their reported totals are one-party or absent by definition.
    contested = house_raw[~house_raw["district"].isin(imputed)]
    rebuilt_raw = ra.to_districts(ra.to_blocks(contested, cross), befs["new"])
    val = ra.validate(rebuilt_raw.drop(index=imputed, errors="ignore"), contested,
                      cfg["validation_tolerance_pts"])
    val.to_csv(out / "validation.csv")
    n_fail = int((~val["pass"]).sum())
    (log.warning if n_fail else log.info)("validation: %d/%d districts outside %.1f pts",
                                          n_fail, len(val), cfg["validation_tolerance_pts"])

    # District comparison table, long format; flag any district (new or old) that draws votes from imputed districts.
    imputed_old = set()
    if imputed:
        imp_blocks = befs["new"][befs["new"].isin(imputed)].index
        imputed_old = set(int(d) for d in befs["old"].reindex(imp_blocks).dropna().unique())
    rows = []
    for (plan, vs_name), t in tables.items():
        rows.append(t.assign(plan=plan, votes=vs_name).rename_axis("district").reset_index())
    comp = pd.concat(rows, ignore_index=True)
    comp["district"] = comp["district"].astype(int)
    comp["imputed_house"] = (comp["votes"] == "house") & (
        ((comp["plan"] == "new") & comp["district"].isin(imputed))
        | ((comp["plan"] == "old") & comp["district"].isin(imputed_old))
    )
    comp.round(4).to_csv(out / "district_comparison.csv", index=False)

    # Proxy-sensitive seats: old-map districts where vote sets disagree on the winner
    old_w = comp[comp["plan"] == "old"].pivot(index="district", columns="votes", values="winner")
    sensitive = old_w[old_w.nunique(axis=1) > 1]
    old_w = old_w.join(plan_overlap(blocks, befs["old"], befs["new"]))
    old_w.to_csv(out / "old_map_winners.csv")

    metrics["_meta"] = {"imputed_house_districts": imputed, "imputation_proxy": impute_with,
                        "proxy_sensitive_old_districts": [int(d) for d in sensitive.index],
                        "validation_failures": n_fail}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.concat(curves).to_csv(out / "swing_curve.csv", index=False)

    if p["districts_old"].exists() and p["districts_new"].exists():
        shapes = {k: gpd.read_file(p[f"districts_{k}"]) for k in ("old", "new")}
        for s in shapes.values():
            s["district"] = pd.to_numeric(s["district"]).astype(int)
        layers = {f"{'2022' if plan == 'old' else '2026'} map · {vs}": (shapes[plan], tables[(plan, vs)])
                  for vs in vote_sets for plan in ("old", "new")}
        mapviz.build_map(layers, str(out / "map.html"))

    seat_line = ", ".join(f"{k}: {v['seats']['D']}D-{v['seats']['R']}R" for k, v in metrics.items() if k != "_meta")
    log.info("seats → %s", seat_line)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    main(ap.parse_args().config)
