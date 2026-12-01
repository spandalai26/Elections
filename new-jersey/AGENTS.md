# AGENTS.md — New Jersey 2026 County Election Analysis

## Project Overview
This project analyzes the November 3, 2026 New Jersey general election across all 21 counties to measure and explain Democratic overperformance ("blue wave") relative to earlier baselines:
- **2025** — Governor (Sherrill v. Ciattarelli) and Assembly.
- **2024** — President (Harris v. Trump), U.S. Senate (Kim v. Bashaw) and U.S. House.
- **2020** — U.S. Senate (Booker v. Mehta): the same office with the same Democratic incumbent as 2026, the cleanest like-for-like comparison.
- **2017 / 2021** — Governor races, for longer-run context.

This is a data-analysis project, not a web service. The FastAPI / SQLAlchemy / PostgreSQL conventions in the parent folder's `CLAUDE.md` do not apply here.

## Core Analytical Goals
1. **Margin Shift Calculation:** Quantify margin swings from each baseline above to 2026 at the county and municipal levels.
2. **Turnout vs. Persuasion:** Decompose Democratic gains into differential partisan turnout (VBM, early voting, Election Day) vs. voter persuasion/ticket-splitting.
3. **Ballot Roll-Off & Ticket Splitting:** Compare U.S. Senate (Cory Booker vs. Justin Murphy), U.S. House (NJ-01 through NJ-12), and County Commissioner/local races.
4. **Demographic & Economic Correlates:** Join election returns with Census ACS demographics and county-level cost-of-living indicators. With only 21 counties, run statistical models at the municipal level (~564 units) and use counties for presentation.

## Data Sources & Ingestion Rules
- **Primary Official Sources:**
  - NJ Division of Elections, per-year pages (`https://www.nj.gov/state/elections/election-information-<year>.shtml`) for certified statewide results with county breakdowns. The 2026 page links certified files that return 404 until state certification (expected early December 2026).
  - [NJ Periodic Election Reporting](https://www.nj.gov/state/elections/election-results-information.shtml) — unofficial daily county reports of ballots cast by vote method (early, Election Day, VBM, provisional) and municipality, through certification. These are ballot counts, not candidate votes. Primary input for Goal 2.
  - Individual County Clerk / Clarity Elections portals (e.g., Clarity ENR JSON/CSV exports and official PDF municipality reports) for precinct and municipal breakdowns.
- **Source priority (always follow this order):** (1) NJ Secretary of State / Division of Elections certified files; (2) county clerk or county board of elections results (county-certified canvass first, then their unofficial results); (3) only if neither has the numbers, media tabulations (AP, Decision Desk HQ, Wikipedia). Check every county's official site before falling back to (3) for that county. Label any (3) data `secondary` and replace it as soon as an official file is posted.
- **Provenance:** Every file in `data/raw/` must record its source URL, access date, and status (`certified` / `unofficial` / `secondary`), either in a header comment or in a sidecar `<file>.source.txt`.
- **Data Hygiene:**
  - Always distinguish between *unofficial/preliminary* counts and *certified* results in metadata and chart footnotes.
  - Account for uncontested races. In 2026, NJ-08 (parts of Essex, Hudson and Union counties) had no Republican nominee; it is the only House district without both a Democrat and a Republican. Filter or normalize it before aggregating county House margins.
  - County district reports suppress low-count cells. Union's 2026 district report prints `*` in the early / Election Day / mail / provisional columns, while the TOTAL column is complete. Use TOTAL for vote totals and treat `*` as suppressed, never as 0. TODO: verify the legal basis (`N.J.S.A. 19:63-22c` is unconfirmed).
  - Clarity ENR contests can list individual write-in names alongside the aggregate write-in / "Personal Choice" row (Burlington, Cumberland). Count only the aggregate row to avoid double-counting.

## Directory Structure
- `data/raw/<year>/` — Unmodified CSVs, JSONs, and PDFs from county clerks and NJ DOS (never overwrite).
- `data/processed/` — Cleaned, standardized county-FIPS-indexed parquet/CSV tables.
- `notebooks/` — Exploratory data analysis and statistical modeling.
- `src/` — Reusable Python modules for scraping, PDF parsing, and metric calculation.
- `tests/` — `pytest` reconciliation and parser tests.
- `outputs/` — Generated charts, GeoJSON maps, and summary tables.

## Coding & Visualization Standards
- **Language:** Python 3.12+ (`pandas`, `geopandas`, `polars`, `statsmodels`, `matplotlib`/`altair`), managed with `uv`.
- **Commands:**
  - Refresh 2026 county results: `uv run python -m src.clarity` (Clarity ENR counties), then `uv run python -m src.county_2026` (parses Clarity + county PDFs in `data/raw/2026/county_pdf/`; Union's 1,490-page report takes ~2 min)
  - Build the county table: `uv run python -m src.build_county_table`
  - Test: `uv run pytest -q`
  - Lint/format: `uv run ruff check --fix src tests && uv run ruff format src tests`
  - Type check: `uv run mypy --strict src`
- **Geographic Keys:**
  - Counties: 5-digit US Census FIPS codes (`34001` through `34041`, odd numbers only).
  - Municipalities: the 4-digit NJ municipal code (2-digit county + 2-digit municipality, as used by the NJ Division of Taxation) as the primary key, plus the 10-digit Census county-subdivision GEOID for ACS joins. Keep a crosswalk in `data/processed/`.
- **Statistical Conventions:**
  - Default margin basis is **share of total votes cast** for the office (including third-party/write-ins), matching AP and DDHQ. Use two-party share only when explicitly labeled (`_2p` suffix).
  - Express partisan lean as `Dem % - Rep %` (e.g., `+5.8` for D+5.8, `-0.3` for R+0.3).
  - Calculate swing from any baseline B as `Margin_2026 - Margin_B`, where `Margin = Dem % - Rep %` (positive = toward Democrats). Name columns `swing_<baseline>_to_<target>`, e.g. `swing_pres24_to_sen26`.
- **Testing:** Write `pytest` unit tests in `tests/` verifying that county vote totals reconcile with state-level totals within expected rounding/redaction tolerances.
