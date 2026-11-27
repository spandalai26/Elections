# Florida 2026 Redistricting Counterfactual

Live story (GitHub Pages): https://spandalai26.github.io/Elections/florida-2026/

Re-aggregates Florida's 2026 precinct votes onto the 2022–2024 congressional map to estimate the seat effect of the 2026 mid-decade redraw. See [METHODOLOGY.md](METHODOLOGY.md) for method and caveats.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -q          # synthetic end-to-end and unit tests, should pass before touching real data
```

## Run now: county-swing mode

Uses the DOS election-night county file and the 2024 precinct zip (unzipped). No geometry needed (optional `build_geo.py` computes area overlap and unchanged districts for `--anchor`).

```powershell
python build_geo.py --old data/plans/P000C0109/P000C0109.shp --new data/plans/EOGPCRP2026.shp --out out_florida
python run_florida.py --enight data/raw/20261103_ElecResultsFL.txt --pct2024 data/raw/pct2024 --out out_florida
```

By default, `--anchor` pins unchanged districts (`1–7, 27, 28`) to their actual 2026 House results while leaving Senate and Governor unanchored (use `--anchor-proxies` to also pin modeled proxy pieces, or `--anchor` with no values to disable anchoring).

Outputs in `out_florida/`: `metrics.json`, `district_comparison.csv`, `swing_curve.csv`, `monte_carlo.json`, `backtest_2024.csv`, `overlap.csv`. Rerun with a fresh download as the count updates, then refresh [index.html](index.html) with:

```powershell
python build_story.py --data out_florida --html index.html
```

## Later: precinct mode (`run.py`), once 2026 precinct files and geometry exist

### Data to collect (into `data/`)

| File | Where | Prep |
|---|---|---|
| `results/fl_2026_precinct_long.csv` | County SOE precinct results (unofficial now); FL DOS statewide precinct file after certification | Long format: `county,precinct,contest,party,votes,district`. `district` required on House rows. Match contest names to `config.yaml`. |
| `precincts/fl_2026_precincts.gpkg` | County SOE GIS downloads | Merge counties; columns `county, precinct, geometry`. IDs must match the results file exactly, including split suffixes. |
| `census/fl_blocks_2020_vap.gpkg` | TIGER `tl_2020_12_tabblock20` + PL 94-171 table P3 | Join P3 total 18+ as `VAP` on `GEOID20`. |
| `plans/P000C0109.txt` | FL EDR, 2022 congressional plan BEF | As downloaded. |
| `plans/EOGPCRP2026.txt` | FL EDR, 2026 plan BEF | As downloaded. |
| `plans/*_shapes.gpkg` | FL EDR shapefiles for both plans | Column `district`. Optional; only needed for `map.html`. |

The precinct file is the hard part. Florida has 67 counties with inconsistent ID formats. Normalize IDs once in a small per-county adapter and commit it; the certified rerun reuses it.

## Run

```powershell
python run.py
```

Check `out/validation.csv` first. If any district misses by more than 0.5 points, fix the crosswalk (usually precinct ID mismatches, see `out/unmatched_precincts.csv`) before reading seat counts.

## Outputs

| File | Contents |
|---|---|
| `metrics.json` | Seats, efficiency gap, mean–median, competitive seats for each plan × vote set; imputed and proxy-sensitive districts |
| `district_comparison.csv` | Every district under both plans and all vote sets |
| `old_map_winners.csv` | Old-map winner per vote set, plus each old district's main 2026 successor and share of population kept |
| `swing_curve.csv` | D seats under uniform swing, per plan and vote set |
| `validation.csv` | Rebuilt vs reported 2026 House margins |
| `map.html` | Toggle old/new lines × vote sets, colored by margin |
