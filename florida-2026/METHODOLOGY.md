# Florida 2026: What If the Map Hadn't Changed?

Counterfactual analysis of Florida's 2026 U.S. House results under the 2022–2024 enacted map (plan `P000C0109`) versus the 2026 mid-decade map (plan `EOGPCRP2026`).

## Question

Florida's 2026 map reworked 21 of 28 districts and targeted four Democratic seats (FL-9, 14, 22, 25). Democrats appear to have held them. That outcome does not mean the map had no effect. It means the effect was smaller than the national swing in this environment. The analysis answers three things:

1. **Seat count under the old map.** Re-aggregate 2026 votes onto the 2022 lines and count winners.
2. **District-level margin shifts.** For each old district, how did its 2026 two-party margin compare to its nearest new district?
3. **Protection curve.** Under a range of statewide environments (uniform swing from D+10 to R+20), how many seats does each map yield? This shows what the map buys in a neutral or GOP-favorable year, which a single wave election hides.

## Mode A (current): county swing on a 2024 precinct baseline

Used while Florida's 2026 results exist only by county (`run_florida.py`).

1. **Old-district pieces.** Each 2024 precinct is assigned to its 2022-plan district through the House race on its ballot. No geometry is needed because 2024 used the 2022 map. Split precincts are divided by House ballots cast in each piece. Old FL-20 had no 2024 race; its Broward and Palm Beach precincts are assigned directly.
2. **Baseline lean.** House set: 2024 House votes (FL-20 imputed from presidential lean plus the statewide House-minus-president gap). Senate and Governor sets: 2024 presidential votes.
3. **County swing.** Each county's 2026 two-party result is imposed on its pieces with one log-odds shift per county, solved by bisection so county totals match exactly. Turnout is scaled to the 2026 county total.
4. **New map & geographic consistency.** House: county × district pieces as reported. Senate/Governor: unchanged districts (`1–7, 27, 28`) retain their exact old-map 2024-presidential-projected county × district votes on both maps—enforcing geographic invariance so identical boundaries produce identical results—while changed districts are shifted from their 2026 House pieces to match each county's Senate/Governor remainder. New FL-10 (no 2026 race, Orange County) is the Orange residual after the contested pieces, with Orange's House total rebuilt from its Senate result.
5. **Backtest.** The within-county uniformity assumption predicts 2024 House results from 2024 presidential precincts with a mean absolute error of 1.61 winning-margin points (0.80 vote-share points) across all 28 districts (max 8.06 in safe FL-24; 1.43 margin points across the 4 competitive 2024 seats within 10 points; +0.59 in FL-15; +3.33 in FL-27).
6. **Monte Carlo.** Log-odds normal noise at the county × district cell ($\sigma \in \{0.05, 0.10, 0.20\}$) and piece level ($\sigma / 2$), independent across cells/pieces conditional on fixed county totals, 2,000 draws per setting. Parameter choice: $\sigma = 0.10$ logit corresponds to roughly 2.5 percentage points of vote-share (5 winning-margin points) of within-county variation near 50/50—conservatively bracketing the 1.61-point winning-margin MAE (0.80 share pts) observed in the 2024 backtest—while $\sigma = 0.05$ (~1.25 share pts) and $\sigma = 0.20$ (~5.0 share pts) provide low/high sensitivity bounds. Note: simulations capture within-county geographic swing uncertainty on the old map only (new-map proxy totals are held fixed)—not candidate/incumbency effects, turnout shifts, or systematic modeling error.

### Results (certified county returns, Nov 16 2026)

Unchanged districts (`build_geo.py`): 1–7 and 28 identical; 27 within 1.5% of area. On House votes, these are pinned to their actual 2026 county × district results (`--anchor 1 2 3 4 5 6 7 27 28`). Leaving FL-27 unanchored shifts the old-map House total from 9 D to 10 D (modeling FL-27 at D+1.7 vs. its R+0.4 / 1,086-vote certified margin), consistent with the 2024 backtest where uniform Miami-Dade swing overstated Democrats in FL-27 by +3.3 points. On Senate and Governor, unchanged districts are held identical across both maps using the old-map presidential-precinct projection so full Monte Carlo uncertainty is preserved without House-incumbency contamination.

| Votes | Old 2022 map | New 2026 map | Net GOP redraw gain | Old-map 90% range (σ = 0.10) |
|---|---|---|---|---|
| House | 9 D / 19 R | 8 D / 20 R | +1 | 8–10 D |
| Senate | 10 D / 18 R | 8 D / 20 R | +2 | 9–11 D |
| Governor | 10 D / 18 R | 8 D / 20 R | +2 | 9–11 D |

- The most likely source of the estimated Republican gain on House votes: old FL-15 (Tampa, modeled D+1.7; won by Democrats in ~77% of medium-variation simulations), split among new 15, 14, 18 and 12.
- The four targeted seats (new 9, 14, 22, 25) went from D cores of 20+ points to D+0.5 to D+5.5. In new FL-25, all four parent old districts (22, 23, 24, 25) were D+20 to D+54 overall, but 20%–50% of their 2024 votes sat in Republican-leaning precincts; stitching the coastal corridor across Broward (D+2.8), Palm Beach (D+4.5), and Miami-Dade (D+8.1) reduced the district to D+4.8.
- Electoral risk & responsiveness (House 2026): districts within 10 points jumped from 10 (old) to 18 (new); within 5 points from 6 to 11; safe Democratic seats (≥10 pts) fell from 8 to 4, and safe Republican seats fell from 10 to 6.
- Swing curves: across 40.0%–46.5% D (including 2024's 42.8% House vote) the new map gives its peak +4 Republican seat advantage (8 D old vs. 4 D new). At 2026's 49.5% the gap shrinks to 1. At 50.0% both give 12. Above 51.4% D the new map crosses over to yield *more* Democratic seats than the old map (majority threshold 51.6% D new vs. 52.6% D old).

**Correction log.**
- **Nov 4:** The first run used county swing without anchoring and gave 11 D on the old map. Against the unchanged districts it was unbiased on average (mean error 0.0) but overstated D by 0.9 pts in FL-7 and 2.5 in FL-27, flipping both. Anchoring removed those false flips.
- **Nov 28 (certified rerun):** Reran on the Nov 16 DOS certified county file (+9,621 two-party House votes, post FL-27 machine recount) and restricted default anchoring to House so Senate/Governor Monte Carlo uncertainty is preserved. House seat counts are unchanged (9 D old vs 8 D new; all 28 seats certified).

**File note:** the election-night file stores tickets as `CanNameFirst` = governor's surname, `CanNameLast` = running mate (e.g. Donalds/Avila, Jolly/Graham). Party totals are unaffected; Governor two-party R share is 50.66%, matching press tallies.

## Mode B (once certified precinct data exists): precinct → block → district

2026 votes are reported by precinct. Precincts don't nest in either district map's legacy lines, so votes are disaggregated to 2020 census blocks and re-aggregated.

```
precinct results (2026, unofficial → certified)
      │  join on county + precinct ID
precinct polygons (2026)
      │  block representative point ∈ precinct polygon
2020 census blocks (with VAP)
      │  votes split ∝ block VAP within precinct
block-level votes
      ├── Block Equivalency File, 2022 plan  →  old-district totals
      └── Block Equivalency File, 2026 plan  →  new-district totals (validation)
```

**Weighting.** Each precinct's votes go to its blocks in proportion to voting-age population (2020 P3). Better weights exist (registered voters geocoded from the voter file, or 2024 turnout), and the pipeline accepts any per-block weight column.

**Validation gate.** Aggregating block votes to the *new* map must reproduce the officially reported 2026 district totals. Target: every district within 0.5 points on two-party margin. If it misses, the crosswalk is wrong and the counterfactual is not trustworthy. This is the single most important check.

**Split precincts.** Florida reports precincts split by district lines as separate units (e.g. `0123.1`, `0123.2`). Each split should map to its own polygon. If only whole-precinct polygons exist, splits are recombined before disaggregation, which costs some precision in exactly the districts being studied.

## Vote proxies (both run, compared)

| Proxy | What it measures | Weakness |
|---|---|---|
| **House votes** | Actual congressional vote | Candidate quality and incumbency don't transfer across districts. Uncontested races need imputation. |
| **Top-of-ticket** (Governor: Donalds v. Jolly; also U.S. Senate) | Partisan lean of the precinct in 2026 | Ignores real House candidate effects. Statewide candidates have their own home bases. |

Where the two proxies disagree on a seat's winner, that seat is reported as **proxy-sensitive** rather than assigned.

**Uncontested House races.** Imputed from the top-of-ticket two-party share in the same precincts, adjusted by the statewide House-minus-governor gap in contested districts. Flagged in all outputs.

## Partisan metrics (both maps, same votes)

- **Seats won** (D/R)
- **Efficiency gap:** (wasted R − wasted D) / total two-party votes. Positive favors D.
- **Mean–median difference:** statewide-mean D share minus median district D share. Positive means the median district is to the right of the state, favoring R.
- **Seats–votes curve** via uniform swing: shift every district's D share by Δ, count seats, Δ ∈ [−20, +10].
- **Competitive seats:** districts with margin < 5 points.

## Caveats to publish with the results

1. **Behavioral counterfactual is unknowable.** Under the old map, different candidates would have run (Moskowitz, Castor and Soto would have faced different challengers or none). Money would have moved differently. This analysis holds 2026 voter behavior fixed and changes only the lines.
2. **Unofficial data first.** Preliminary results change. The pipeline reruns on certified files without code changes.
3. **Ecological assumption.** Votes are assumed spread evenly by VAP within a precinct. Large rural precincts with uneven settlement are the main error source.
4. **Incumbency is baked into House votes.** An incumbent's personal vote in their 2026 district gets redistributed into old-map districts they weren't running in.
5. **County-level returns only.** All 28 seats are certified (as of Nov 16, including FL-27 after its Nov 10 machine recount), but Florida DOS has not yet published the 2026 statewide precinct-level archive needed for Mode B.

## Data sources

| Data | Source | Notes |
|---|---|---|
| 2026 precinct results | County Supervisor of Elections sites (unofficial); FL Division of Elections statewide precinct file (after certification) | Normalize to `county, precinct, contest, party, votes` |
| 2026 precinct polygons | County SOE GIS portals; Redistricting Data Hub / VEST once released | Polygons must match the 2026 precinct IDs |
| 2020 census blocks + VAP | Census TIGER/Line `tl_2020_12_tabblock20` + PL 94-171 P3 | 2020 blocks underlie both plans |
| 2022 plan BEF | FL Office of Economic & Demographic Research, plan `P000C0109` | Block → old district |
| 2026 plan BEF | FL EDR, `EOGPCRP2026.txt` | Block → new district; used for validation |
| District shapes (both plans) | FL EDR shapefiles | Map rendering only |

## Outputs

- `out/district_comparison.csv`: old vs new district, D/R votes, margin, winner, per proxy
- `out/metrics.json`: seats, efficiency gap, mean–median, per map per proxy
- `out/swing_curve.csv`: seats by uniform swing, per map
- `out/validation.csv`: reconstructed vs reported new-map totals
- `out/map.html`: interactive map, toggle old/new lines, colored by 2026 margin
