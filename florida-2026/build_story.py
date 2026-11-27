"""Refresh embedded DATA in index.html from run_florida.py outputs.

python build_story.py --data out_florida --html index.html
Preserves the SVG map paths and viewBox already embedded in the HTML file.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

DATA_RE = re.compile(r"const DATA = (\{.*?\});", re.DOTALL)


def load_story_data(out_dir: str | Path, existing: dict) -> dict:
    out = Path(out_dir)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(out / "district_comparison.csv")
    comp["district"] = comp["district"].astype(int)
    mc = json.loads((out / "monte_carlo.json").read_text(encoding="utf-8"))
    bt = pd.read_csv(out / "backtest_2024.csv")

    overlap = existing["overlap"]
    ov_path = out / "overlap.csv"
    if ov_path.exists():
        ov = pd.read_csv(ov_path)
        overlap = [
            [int(r.old), int(r.new), round(float(r.share_of_old), 3), round(float(r.share_of_new), 3)]
            for r in ov.itertuples(index=False)
        ]

    sets = {}
    for vs in ("house", "senate", "governor"):
        sub_mc = [
            {
                "sd": float(row["sd_logit"]),
                "dist": {str(k): int(v) for k, v in row["seat_dist"].items()},
                "mean": float(row["mean_d_seats"]),
                "p5": int(row["p5"]),
                "p95": int(row["p95"]),
                "pd": {str(k): float(v) for k, v in row["p_dem"].items()},
            }
            for row in mc
            if row["votes"] == vs
        ]
        uni = comp[(comp["plan"] == "old_2022_uniform") & (comp["votes"] == vs)]
        entry = {"uniform_seats": int((uni["d_share"] > 0.5).sum()), "mc": sub_mc}
        for plan in ("old_2022", "new_2026"):
            p = comp[(comp["plan"] == plan) & (comp["votes"] == vs)].sort_values("district")
            m = metrics[f"{plan}/{vs}"]
            entry[plan] = {
                "districts": [{"d": int(r.district), "s": round(float(r.d_share), 4)} for r in p.itertuples(index=False)],
                "base": float(m["statewide_d_share"]),
                "eg": float(m["efficiency_gap"]),
            }
        sets[vs] = entry

    meta = metrics.get("_meta", {})
    return {
        "viewBox": existing["viewBox"],
        "maps": existing["maps"],
        "overlap": overlap,
        "sets": sets,
        "backtest": {
            "mae": round(float(bt["error_pts"].abs().mean()), 2),
            "max": round(float(bt["error_pts"].abs().max()), 2),
        },
        "anchored_districts": [int(d) for d in meta.get("anchored_districts", [])],
        "anchored_vote_sets": list(meta.get("anchored_vote_sets", ["house", "senate", "governor"])),
    }


def update_story_html(out_dir: str | Path, html_path: str | Path, dest_path: str | Path | None = None) -> dict:
    src = Path(html_path)
    text = src.read_text(encoding="utf-8")
    match = DATA_RE.search(text)
    if not match:
        raise ValueError(f"could not locate 'const DATA = ...;' in {src}")
    existing = json.loads(match.group(1))
    updated = load_story_data(out_dir, existing)
    payload = json.dumps(updated, separators=(",", ":"))
    new_text = text[: match.start(1)] + payload + text[match.end(1) :]
    Path(dest_path or src).write_text(new_text, encoding="utf-8")
    return updated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out_florida", help="directory with run_florida.py outputs")
    ap.add_argument("--html", default="index.html", help="story HTML file to update")
    ap.add_argument("--out", default=None, help="optional destination HTML path (defaults to in-place)")
    a = ap.parse_args()
    update_story_html(a.data, a.html, a.out)


if __name__ == "__main__":
    main()
