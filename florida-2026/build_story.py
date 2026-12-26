"""Refresh embedded DATA and static fallback HTML in index.html from run_florida.py outputs.

python build_story.py --data out_florida --html index.html
Preserves the SVG map paths and viewBox already embedded in the HTML file, and pre-renders
default 2026 House tables and core findings into static HTML slots so non-JS readers see full results.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

DATA_RE = re.compile(r"const DATA = (\{.*?\});", re.DOTALL)


def _fmt_margin(share: float) -> str:
    m = (share - 0.5) * 200.0
    return f"{'D+' if m > 0 else 'R+'}{abs(m):.1f}"


def _seats_at(plan: dict, target_share: float) -> int:
    base = plan["base"]
    return sum(1 for d in plan["districts"] if d["s"] + (target_share - base) > 0.5)


def _replace_slot(text: str, name: str, inner_html: str) -> str:
    pat = re.compile(rf"(<!-- STATIC:{name} -->).*?(<!-- /STATIC:{name} -->)", re.DOTALL)
    return pat.sub(lambda m: f"{m.group(1)}{inner_html}{m.group(2)}", text)


def load_story_data(out_dir: str | Path, existing: dict) -> dict:
    out = Path(out_dir)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(out / "district_comparison.csv")
    comp["district"] = comp["district"].astype(int)
    mc = json.loads((out / "monte_carlo.json").read_text(encoding="utf-8"))
    bt = pd.read_csv(out / "backtest_2024.csv")

    overlap = existing["overlap"]
    overlap_basis = existing.get("overlap_basis", "area")
    ov_path = out / "overlap.csv"
    if ov_path.exists():
        ov = pd.read_csv(ov_path)
        if {"share_of_old_votes", "share_of_new_votes"}.issubset(ov.columns):
            overlap_basis = "votes"
            c_old, c_new = "share_of_old_votes", "share_of_new_votes"
        elif {"share_of_old_pop", "share_of_new_pop"}.issubset(ov.columns):
            overlap_basis = "population"
            c_old, c_new = "share_of_old_pop", "share_of_new_pop"
        else:
            overlap_basis = "area"
            c_old, c_new = "share_of_old", "share_of_new"
        overlap = [
            [int(r.old), int(r.new), round(float(getattr(r, c_old)), 3), round(float(getattr(r, c_new)), 3)]
            for r in ov.itertuples(index=False)
        ]

    meta = metrics.get("_meta", {})
    curve_comp = meta.get("curve_comparison", {})
    hist_baselines = meta.get("historical_baselines", {})

    sets = {}
    for vs in ("house", "senate", "governor"):
        sub_mc = []
        for row in mc:
            if row["votes"] != vs:
                continue
            sd = float(row["sd_logit"])
            dist = {str(k): int(v) for k, v in row["seat_dist"].items()}
            tot_draws = sum(dist.values()) or 1
            new_d = int(row.get("new_d_seats", 8))
            diff_dist = row.get("diff_dist")
            if diff_dist is None:
                diff_dist = {str(int(k) - new_d): int(v) for k, v in dist.items()}
            else:
                diff_dist = {str(k): int(v) for k, v in diff_dist.items()}
            prob_gop = row.get("prob_gop_advantage")
            if prob_gop is None:
                prob_gop = round(sum(v for k, v in dist.items() if int(k) > new_d) / tot_draws, 3)
            mean_d = float(row["mean_d_seats"])
            mean_gop = row.get("mean_gop_advantage", round(mean_d - new_d, 2))
            sub_mc.append({
                "sd": sd,
                "sd_piece": float(row.get("sd_piece", round(sd / 2.0, 4))),
                "sims": int(row.get("sims", tot_draws)),
                "dist": dist,
                "diff_dist": diff_dist,
                "mean": mean_d,
                "mean_gop_adv": float(mean_gop),
                "prob_gop_adv": float(prob_gop),
                "p5": int(row["p5"]),
                "p95": int(row["p95"]),
                "pd": {str(k): float(v) for k, v in row["p_dem"].items()},
            })
        uni = comp[(comp["plan"] == "old_2022_uniform") & (comp["votes"] == vs)]
        entry = {
            "uniform_seats": int((uni["d_share"] > 0.5).sum()),
            "mc": sub_mc,
            "curve": curve_comp.get(vs, {}),
            "baselines": hist_baselines.get(vs, []),
        }
        for plan in ("old_2022", "new_2026"):
            p = comp[(comp["plan"] == plan) & (comp["votes"] == vs)].sort_values("district")
            m = metrics[f"{plan}/{vs}"]
            entry[plan] = {
                "districts": [{"d": int(r.district), "s": round(float(r.d_share), 4)} for r in p.itertuples(index=False)],
                "base": float(m["statewide_d_share"]),
                "eg": float(m["efficiency_gap"]),
                "mm": float(m["mean_median"]),
                "comp": m.get("competitiveness", {}),
                "exposure": m.get("exposure", {}),
                "maj_d": m.get("majority_d_share"),
                "maj_r": m.get("majority_r_share"),
                "resp": m.get("responsiveness_45_55"),
            }
        sets[vs] = entry

    bt_summary = meta.get("backtest_summary") or {
        "unit": "winning_margin_pts",
        "mae": round(float(bt["error_pts"].abs().mean()), 2),
        "mae_vote_share": round(float(bt["error_pts"].abs().mean() / 2.0), 2),
        "max": round(float(bt["error_pts"].abs().max()), 2),
    }

    return {
        "viewBox": existing["viewBox"],
        "maps": existing["maps"],
        "overlap": overlap,
        "overlap_basis": overlap_basis,
        "sets": sets,
        "backtest": bt_summary,
        "fl27_sensitivity": meta.get("fl27_sensitivity"),
        "precinct_context": meta.get("precinct_context", {}),
        "anchored_districts": [int(d) for d in meta.get("anchored_districts", [])],
        "anchored_vote_sets": list(meta.get("anchored_vote_sets", ["house"])),
        "consistent_proxy_sets": list(meta.get("consistent_proxy_sets", [])),
        "sims": int(meta.get("sims", sets["house"]["mc"][0]["sims"] if sets["house"]["mc"] else 2000)),
    }


def render_static_slots(text: str, data: dict) -> str:
    """Pre-render default 2026 House findings into static HTML comment slots for no-JS accessibility."""
    hs = data["sets"]["house"]
    old_p, new_p = hs["old_2022"], hs["new_2026"]
    old_d = sum(1 for x in old_p["districts"] if x["s"] > 0.5)
    new_d = sum(1 for x in new_p["districts"] if x["s"] > 0.5)
    diff = old_d - new_d
    old_map = {x["d"]: x["s"] for x in old_p["districts"]}
    new_map = {x["d"]: x["s"] for x in new_p["districts"]}

    # 1. Seat bars & caption
    def _sq_row(label: str, d_cnt: int, cls: str) -> str:
        sqs = "".join(f'<span class="sq {"D" if i < d_cnt else "R"}"></span>' for i in range(28))
        return (
            f'<div class="seatrow"><span class="lab {cls}">{label}</span>'
            f'<div class="squares">{sqs}</div>'
            f'<span class="tally"><span class="d">{d_cnt} D</span> Â· <span class="r">{28 - d_cnt} R</span></span></div>'
        )

    seats_html = (
        _sq_row("2022 map (old)", old_d, "o")
        + _sq_row("2026 map (new)", new_d, "n")
        + f'<div class="seat-callout">Estimated redraw effect on 2026 House votes: <strong class="r">+{diff} Republican seat{"s" if diff != 1 else ""}</strong> ({old_d} D old vs. {new_d} D new)</div>'
    )
    text = _replace_slot(text, "SEATS", seats_html)
    seat_cap = (
        f"Statewide two-party Democratic House vote: {new_p['base']*100:.1f}%. "
        f"Difference: {diff} seat{'s' if diff != 1 else ''}. "
        f"Efficiency gap {old_p['eg']*100:.1f}% old vs. {new_p['eg']*100:.1f}% new (negative favors Republicans)."
    )
    text = _replace_slot(text, "SEAT_CAP", seat_cap)

    # 2. Three-scenario comparison card
    b24 = next((b["share"] for b in hs.get("baselines", []) if b["year"] == 2024), 0.4283)
    sc_rows = [
        ("At 2024 House vote levels", b24),
        ("At 2026 House vote levels", new_p["base"]),
        ("At 50.0% Democratic vote", 0.500),
    ]
    sc_parts = []
    for title, sh in sc_rows:
        o_s, n_s = _seats_at(old_p, sh), _seats_at(new_p, sh)
        gap = o_s - n_s
        note = (
            f"{gap}-seat Republican advantage from the redraw ({o_s} D old vs. {n_s} D new)"
            if gap > 0
            else (
                f"No additional Republican seats from the redraw (both maps yield {n_s} D / {28 - n_s} R)"
                if gap == 0
                else f"{-gap}-seat Democratic advantage from the redraw ({o_s} D old vs. {n_s} D new)"
            )
        )
        sc_parts.append(
            f'<div class="scen-group"><div class="scen-head"><span>{title}</span><span class="num">{sh*100:.1f}% D</span></div>'
            f'<div class="scen-bar"><span class="lab o">Old map</span><div class="track"><span class="fill o" style="width:{o_s/28*100:.1f}%"></span></div><span class="num">{o_s} D</span></div>'
            f'<div class="scen-bar"><span class="lab n">New map</span><div class="track"><span class="fill n" style="width:{n_s/28*100:.1f}%"></span></div><span class="num">{n_s} D</span></div>'
            f'<div class="scen-note">{note}</div></div>'
        )
    text = _replace_slot(text, "SCENARIOS", "".join(sc_parts))

    # 3. Four targeted Democratic seats narrow-margins bars
    tgt_order = sorted([9, 14, 22, 25], key=lambda d: new_map[d])
    tgt_bars = []
    for d in tgt_order:
        m = (new_map[d] - 0.5) * 200.0
        w_pct = max(4.0, min(100.0, m / 6.5 * 100.0))
        tgt_bars.append(
            f'<div class="narrow-row"><span class="num">FL-{d}</span>'
            f'<div class="track"><span class="fill dem" style="width:{w_pct:.1f}%"></span></div>'
            f'<span class="num d">{_fmt_margin(new_map[d])}</span></div>'
        )
    text = _replace_slot(text, "TARGETS_NARROW", "".join(tgt_bars))

    # 4. Stacked Safe R / Competitive / Safe D comparison + electoral risk summary table
    oc, nc = old_p.get("comp", {}), new_p.get("comp", {})
    oe, ne = old_p.get("exposure", {}), new_p.get("exposure", {})
    if oc and nc:
        def _stack_row(label: str, cdict: dict) -> str:
            sr, comp10, sd = cdict.get("safe_r", 0), cdict.get("within_10", 0), cdict.get("safe_d", 0)
            return (
                f'<div class="stack-row"><span class="stack-lbl">{label}</span>'
                f'<div class="stack-bar" role="img" aria-label="{label}: {sr} safe R, {comp10} competitive, {sd} safe D">'
                f'<span class="seg-r" style="width:{sr/28*100:.2f}%">{sr}</span>'
                f'<span class="seg-c" style="width:{comp10/28*100:.2f}%">{comp10}</span>'
                f'<span class="seg-d" style="width:{sd/28*100:.2f}%">{sd}</span>'
                f'</div></div>'
            )
        stack_html = _stack_row("2022 map (old)", oc) + _stack_row("2026 map (new)", nc)
        text = _replace_slot(text, "STACK_BAR", stack_html)

        risk_html = (
            f"<tr><td>Competitive seats (&lt;2 pts)</td><td>{oc.get('within_2', 0)}</td><td>{nc.get('within_2', 0)}</td></tr>"
            f"<tr><td>Competitive seats (&lt;5 pts)</td><td>{oc.get('within_5', 0)}</td><td>{nc.get('within_5', 0)}</td></tr>"
            f"<tr><td>Competitive seats (&lt;10 pts)</td><td>{oc.get('within_10', 0)}</td><td>{nc.get('within_10', 0)}</td></tr>"
            f"<tr><td>Safe Democratic seats (â‰¥10 pts)</td><td>{oc.get('safe_d', 0)}</td><td>{nc.get('safe_d', 0)}</td></tr>"
            f"<tr><td>Safe Republican seats (â‰¥10 pts)</td><td>{oc.get('safe_r', 0)}</td><td>{nc.get('safe_r', 0)}</td></tr>"
            f"<tr><td>D seats lost in a âˆ’2 pt vote-share shift</td><td>{oe.get('d_lost_minus_2', 0)}</td><td>{ne.get('d_lost_minus_2', 0)}</td></tr>"
            f"<tr><td>D seats lost in a âˆ’3 pt vote-share shift</td><td>{oe.get('d_lost_minus_3', 0)}</td><td>{ne.get('d_lost_minus_3', 0)}</td></tr>"
            f"<tr><td>R seats lost in a +2 pt vote-share shift</td><td>{oe.get('r_lost_plus_2', 0)}</td><td>{ne.get('r_lost_plus_2', 0)}</td></tr>"
            f"<tr><td>Statewide D vote for 15-seat majority</td><td>{old_p['maj_d']*100:.1f}%</td><td>{new_p['maj_d']*100:.1f}%</td></tr>"
            f"<tr><td>Responsiveness (seats per 1-pt swing, 45â€“55% D)</td><td>{old_p['resp']:.1f}</td><td>{new_p['resp']:.1f}</td></tr>"
        )
        text = _replace_slot(text, "RISK_SUMMARY", risk_html)

    # 5. Targeted districts crosswalk table & FL-15 caption
    trows = []
    for d in (9, 14, 22, 25):
        src = sorted([r for r in data["overlap"] if r[1] == d and r[3] >= 0.05], key=lambda x: -x[3])
        s_str = " Â· ".join(
            f'old {r[0]} ({round(r[3]*100)}%, <span class="{"d" if old_map[r[0]] > 0.5 else "r"}">{_fmt_margin(old_map[r[0]])}</span>)'
            for r in src
        )
        trows.append(
            f'<tr><td>FL-{d}</td><td class="{"d" if new_map[d] > 0.5 else "r"}">{_fmt_margin(new_map[d])}</td><td class="l">{s_str}</td></tr>'
        )
    text = _replace_slot(text, "TARGET_TABLE", "".join(trows))

    sp15 = sorted([r for r in data["overlap"] if r[0] == 15 and r[2] >= 0.05], key=lambda x: -x[2])
    basis_lbl = "votes" if data["overlap_basis"] == "votes" else ("population" if data["overlap_basis"] == "population" else "land area")
    fl15_html = (
        f'Most likely source of the estimated Republican gain: <span class="o">old FL-15</span> '
        f'({_fmt_margin(old_map[15])} modeled) was split among '
        + ", ".join(f"new {r[1]} ({round(r[2]*100)}% of its {basis_lbl}, {_fmt_margin(new_map[r[1]])})" for r in sp15)
        + "."
    )
    text = _replace_slot(text, "FL15", fl15_html)

    # 6. Monte Carlo summary, FL-15 sensitivity table & close-districts table
    mc_list = hs["mc"]
    med = mc_list[1] if len(mc_list) > 1 else mc_list[0]
    mc_cap = (
        f"Across {med['sims']:,} simulations (medium within-county variation, Ïƒ = {med['sd']:.2f} logit), "
        f"{med['prob_gop_adv']*100:.0f}% show a Republican seat advantage from the redraw "
        f"(mean +{med['mean_gop_adv']:.2f} seats; old-map mean {med['mean']:.2f} D, 90% range {med['p5']}â€“{med['p95']} D vs. {new_d} D actual)."
    )
    text = _replace_slot(text, "MC_CAP", mc_cap)

    sens_labels = ["Low (Ïƒ = 0.05)", "Medium (Ïƒ = 0.10)", "High (Ïƒ = 0.20)"]
    sens_rows = []
    for idx, row in enumerate(mc_list):
        lbl = sens_labels[idx] if idx < len(sens_labels) else f"Ïƒ = {row['sd']:.2f}"
        fl15_p = round(row["pd"].get("15", 0.0) * 100)
        adv_p = round(row["prob_gop_adv"] * 100)
        sens_rows.append(
            f"<tr><td>{lbl}</td><td>{fl15_p}%</td><td>{adv_p}%</td><td>+{row['mean_gop_adv']:.2f}</td></tr>"
        )
    text = _replace_slot(text, "MC_SENS", "".join(sens_rows))

    anchored = set(data.get("anchored_districts", []))
    close_dists = sorted(
        [x for x in old_p["districts"] if (0.02 < med["pd"].get(str(x["d"]), 0) < 0.98) or abs((x["s"] - 0.5) * 200) < 6],
        key=lambda x: abs(x["s"] - 0.5),
    )
    pd_rows = []
    for x in close_dists:
        d = x["d"]
        p = round(med["pd"].get(str(d), 0) * 100)
        w = "D" if x["s"] > 0.5 else "R"
        tag = " (actual)" if d in anchored else ""
        pd_rows.append(f'<tr><td>FL-{d}{tag}</td><td>{_fmt_margin(x["s"])}</td><td>{p}%</td><td><span class="pill {w}">{w}</span></td></tr>')
    text = _replace_slot(text, "MC_TABLE", "".join(pd_rows))

    # 7. Backtest & revision inline values
    bt = data["backtest"]
    w10 = bt.get("within_10", {})
    bt_text = (
        f"{bt['mae']:.2f} winning-margin points ({bt.get('mae_vote_share', bt['mae']/2):.2f} vote-share points) on average across all 28 seats "
        f"(worst {bt['max']:.2f} in safe FL-24; "
        f"{w10.get('mae', bt['mae']):.2f} margin points across the {w10.get('n', 4)} competitive 2024 seats within 10 points; "
        f"+{bt.get('fl15_error_pts', 0.59):.2f} in FL-15)."
    )
    text = _replace_slot(text, "BACKTEST", bt_text)
    text = _replace_slot(text, "REV", f"{old_d} D on House votes")

    fl27 = data.get("fl27_sensitivity")
    if fl27:
        fl27_html = (
            f"FL-27 sensitivity: anchoring FL-27 (R+{abs(fl27['fl27_actual_margin_pts']):.1f}, "
            f"{fl27['fl27_actual_vote_margin']:,}-vote margin; &lt;1.5% area changed) yields "
            f"{fl27['anchored_old_d_seats']} D on the old map (+{fl27['anchored_old_d_seats'] - fl27['new_d_seats']} GOP seat). "
            f"Leaving FL-27 unanchored projects FL-27 at D+{fl27['fl27_unanchored_margin_pts']:.1f} "
            f"({fl27['unanchored_old_d_seats']} D old, +{fl27['unanchored_old_d_seats'] - fl27['new_d_seats']} GOP seats)â€”consistent "
            f"with the 2024 backtest, where uniform Miami-Dade county swing overstated Democrats in FL-27 by +{fl27['fl27_backtest_2024_error_pts']:.1f} points."
        )
        text = _replace_slot(text, "FL27_NOTE", fl27_html)

    return text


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
    new_text = render_static_slots(new_text, updated)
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
