# AGENTS.md

## Project Overview
Florida redistricting modeling and electoral simulation pipeline in Python 3.15, paired with a self-contained, zero-framework static interactive story (`index.html`) hosted on GitHub Pages.

## Architecture & Directory Structure
- `config.yaml`: Central pipeline configuration (`PyYAML >=6.0`).
- `flcf/`: Core Python package:
  - `flcf/crosswalk.py`: Block-to-precinct crosswalks, spatial joins (`sjoin`, `sjoin_nearest`), and plan area overlays using `GeoPandas (>=1.0)` and `Shapely`.
  - `flcf/mapviz.py`: Interactive Leaflet map generation (`map.html`) for Mode B using `Folium (>=0.17)` and `Branca`.
- Top-Level Pipeline & Build Scripts:
  - `run_florida.py`: Mode A simulation CLI — county-swing counterfactual projection on 2024 precincts, anchoring, backtest, swing curves, and Monte Carlo simulations (`out_florida/`).
  - `run.py`: Mode B counterfactual CLI — precinct → 2020 census block → district re-aggregation, validation, and Folium map generation driven by `config.yaml`.
  - `build_geo.py`: Geospatial plan overlap (`overlap.csv`) and unchanged-district detection for `--anchor`.
  - `build_story.py`: Refreshes and injects inline `DATA` JSON into `index.html`.
- Published Frontend Artifacts:
  - `index.html`: Self-contained single-file interactive explainer (HTML/CSS/Vanilla JS + inline JSON `DATA`).
  - `map.html`: Generated Folium/Leaflet interactive map output for Mode B.
  - `.nojekyll`: Required root marker for GitHub Pages static deployment from `main`.
- `tests/` & `pyproject.toml`: Automated `pytest (>=8.0)` test suite and project configuration.

## Build, Run & Test Commands

### Python Environment & Testing (`.venv`, Python 3.15)
- Activate virtual environment: `source .venv/bin/activate` (or run `.venv/bin/python` / `.venv/bin/pytest` directly).
- Run test suite: `.venv/bin/pytest`
- Inspect script CLI options: `.venv/bin/python <script>.py --help`

### Pipeline & Story Build Commands
- **Mode A simulation CLI (`run_florida.py`):**
  ```powershell
  .venv\Scripts\python.exe run_florida.py --enight data/raw/20261103_ElecResultsFL.txt --pct2024 data/raw/pct2024 --out out_florida
  ```
  - `--enight <path>` *(required)*: Florida DOS county results file (`20261103_ElecResultsFL.txt`).
  - `--pct2024 <dir>` *(required)*: Directory of 2024 county precinct files (`*_PctResults*.txt`).
  - `--out <dir>` *(default: `out_florida`)*: Output directory (`metrics.json`, `district_comparison.csv`, `swing_curve.csv`, `monte_carlo.json`, `backtest_2024.csv`).
  - `--sims <int>` *(default: `300`)*: Monte Carlo draws per noise level.
  - `--mc-sd <float ...>` *(default: `0.05 0.10 0.20`)*: Within-county log-odds standard deviations for Monte Carlo noise.
  - `--anchor [<int ...>]` *(default: `1 2 3 4 5 6 7 27 28`)*: Unchanged districts pinned to actual 2026 House results (pass `--anchor` empty to disable).
  - `--anchor-proxies` *(flag, default: off)*: Also pin Senate/Governor to House-derived proxy pieces (off by default to preserve Monte Carlo variance).
- **Mode B block-level counterfactual CLI (`run.py`):**
  ```powershell
  .venv\Scripts\python.exe run.py --config config.yaml
  ```
  - `--config <path>` *(default: `config.yaml`)*: Pipeline YAML configuration (inputs, contests, weight column, validation tolerance, output directory).
- **Plan overlap & unchanged-district check (`build_geo.py`):**
  ```powershell
  .venv\Scripts\python.exe build_geo.py --old data/plans/P000C0109/P000C0109.shp --new data/plans/EOGPCRP2026.shp --out out_florida --unchanged-tol 0.015
  ```
  - `--old <path>`, `--new <path>` *(required)*: 2022 and 2026 plan shapefiles/GeoPackages.
  - `--out <dir>` *(default: `out_florida`)*: Output directory for `overlap.csv`.
  - `--unchanged-tol <float>` *(default: `0.015`)*: Max symmetric-difference area ratio to classify a district as unchanged.
- **Refresh inline `DATA` in published story (`build_story.py`):**
  ```powershell
  .venv\Scripts\python.exe build_story.py --data out_florida --html index.html
  ```
  - `--data <dir>` *(default: `out_florida`)*: Directory containing `run_florida.py` outputs.
  - `--html <path>` *(default: `index.html`)*: Story HTML file to refresh.
  - `--out <path>` *(optional)*: Destination HTML path (updates `--html` in place when omitted).

### Frontend Preview & Hosting
- Local preview: Open `index.html` or `map.html` directly via `file://` or run `.venv/bin/python -m http.server 8000`.
- Deployment: Commit updated static artifacts to `main` (keep `.nojekyll` intact).

## Code Standards & Conventions

### Python Modeling & Geospatial (`flcf/`, `build_*.py`)
- **Runtime & CLI:** Target Python 3.15 inside `.venv/`. Use standard-library `argparse` for CLI flags, `logging` (avoid raw `print()` in library modules), and `PyYAML` for `config.yaml` settings.
- **Statistical & Electoral Modeling (`pandas >=2.1`, `numpy >=1.26`):** Preserve vectorized implementations for bisection logit county-swing projections, Monte Carlo simulations, and partisan fairness metrics (efficiency gap, mean–median difference, uniform-swing curves). Do not replace vectorized NumPy/pandas operations with slow Python row loops.
- **Coordinate Reference System (`GeoPandas >=1.0`, `Shapely`):** Always reproject to **EPSG:3086 (Florida GDL Albers)** before computing area overlays, spatial joins (`sjoin`, `sjoin_nearest`), or block-to-precinct crosswalk weights.
- **Testing:** Add or update unit tests in `tests/` whenever modifying crosswalk weights, electoral metrics, or simulation logic, and verify `.venv/bin/pytest` passes before finishing.

### Published Interactive Story (`index.html`)
- **Zero-Framework Single-File Constraint:** Keep `index.html` 100% self-contained with zero npm/Vite bundlers, no React/Vue, and no external runtime JSON fetches (preserve `file://` compatibility).
- **Hand-Rolled Inline SVG:** Maintain pure Vanilla DOM/SVG rendering for paired district maps (pre-simplified SVG paths with dynamic `viewBox` zoom), uniform-swing curves, margin dot strips, and Monte Carlo histograms. Do not introduce D3.js or Chart.js into `index.html`.
- **Styling & Typography:** Use existing CSS Custom Properties, automatic Light/Dark mode (`prefers-color-scheme`), and Google Fonts (**Archivo**, **Literata**, **IBM Plex Mono**).
- **Data Refresh Workflow:** Never manually edit the inline `DATA` payload inside `index.html`—update upstream modeling outputs and regenerate via `.venv/bin/python build_story.py`.

## Boundaries & Gotchas
- Never delete `.nojekyll` or commit `.venv/`, large raw Florida DOS tab-delimited dumps, or temporary GeoPackages/Shapefiles unless explicitly tracked.
- Keep Mode B (`flcf/mapviz.py` + Folium/Branca -> `map.html`) decoupled from the lightweight hand-rolled SVG explainer (`index.html`).
- Verify both `.venv/bin/pytest` and a `file://` browser check of `index.html` after cross-stack updates.