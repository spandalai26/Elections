# New Jersey 2026 County Election Analysis

Data ingestion and analysis pipeline comparing November 3, 2026 New Jersey statewide election results across all 21 counties against 2017–2025 certified baselines.

## Setup & Commands

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```powershell
# Refresh 2026 Clarity ENR county summaries
uv run python -m src.clarity

# Parse 2026 Clarity summaries + county clerk PDFs into sen26_county_official.csv and house26_county_district.csv
uv run python -m src.county_2026

# Build 2017-2026 county margins table into data/processed/county_margins.csv
uv run python -m src.build_county_table

# Build 2026 Senate-vs-House comparison across all 21 counties (and 12 House districts)
uv run python -m src.build_senate_vs_house

# Fetch NJGIN 21-county boundary GeoJSON and build the Two-Stage Wave story datasets & GitHub Pages bundle
uv run python -m src.fetch_nj_counties
uv run python -m src.two_stage_story

# Fetch Ocean County 2020/2024/2025 baselines & 2026 precinct geometry, then build Ocean story datasets & GitHub Pages bundle
uv run python -m src.fetch_ocean
uv run python -m src.ocean_story

# Fetch 2022/2024 House baselines, Bergen baselines & CD/Bergen GeoJSON, then build Story 03 datasets & GitHub Pages bundle
uv run python -m src.fetch_house_story
uv run python -m src.house_story

# Fetch 2020-2026 NJ turnout, SVRS registration & Clarity vote-method files, then build Story 04 datasets & GitHub Pages bundle
uv run python -m src.fetch_turnout_story
uv run python -m src.turnout_story

# Fetch 2020-2026 NJ DOS municipal PDFs, ACS 2024, NJ Taxation & NJGIN/NJDEP GeoJSON, then build Story 05 datasets & GitHub Pages bundle
uv run python -m src.fetch_municipal_story
uv run python -m src.municipal_data
uv run python -m src.municipal_story

# Quality checks
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy --strict src tests
```

## Raw Data Provenance

Small archival sources (2017–2025 NJ DOS certified statewide PDFs, 2026 Clarity ENR JSONs, the hand-transcribed DDHQ fallback CSV, Warren County's browser-saved PDF, and all `.source.txt` provenance sidecars) are committed under `data/raw/`.

Larger re-downloadable PDFs (`data/raw/2026/county_pdf/` except `warren.pdf`, `data/raw/2026/periodic/*.pdf`, and `data/raw/*/municipal/*.pdf`) are ignored by git; see each file's corresponding `.source.txt` sidecar for the official source URL to re-download locally.
