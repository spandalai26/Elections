# Closest House Races of 2026

A scroll story about the five closest U.S. House races of the November 3, 2026 midterms
(MN-1, NC-3, NC-5, TN-4, FL-27). Each chapter flies a map to the district's actual 2026 boundary.

Published on GitHub Pages: https://spandalai26.github.io/Elections/2026-closest-house-races/
Also published as a private Claude artifact: https://claude.ai/artifact/BR6VP6bogR14JKUeJip3Up
Everything shown is in this folder.

## Files

| Path | What it is |
|---|---|
| `index.html` | Standalone GitHub Pages entry point: loads D3, fetches `story/index.html` and `data/*` directly in the browser. |
| `story/index.html` | The story page: text, layout, and the map code (d3). |
| `data/races.csv` | Results for the five races, with a source URL per row. Compiled by hand from the sources below, as of Nov 24, 2026. |
| `data/districts.geo.json` | The five district boundaries, as GeoJSON (built by `scripts/build_geo.py`). |
| `data/districts_2024.geo.json` | Previous 2024 (119th Congress) district boundaries for redistricting overlays on NC-3, TN-4 and FL-27 (built by `scripts/build_geo.py`). |
| `data/basemap.geo.json` | State outlines for the national view and locator insets, plus county outlines around each district, as GeoJSON. |
| `data/precincts.geo.json` | Precinct-level polygons and vote tallies for MN-1, NC-3 and NC-5 (built by `scripts/build_precincts.py`). |
| `data/places.csv` | Town labels for the close-up maps (name, state, latitude, longitude). |
| `data/county_results.csv` | Votes by county (or the part of a county inside the district) for MN-1, NC-3, NC-5 and TN-4, with a point inside each county part for the map's circles. Built by `scripts/build_results.py`. |
| `data/county_results.json` | The same rows plus the build script's code, which is the file the artifact reads. |
| `scripts/build_results.py` | Adds up the precinct or county results into county parts and places each circle. |
| `scripts/build_precincts.py` | Joins MN-1, NC-3 and NC-5 precinct results to official precinct boundaries and writes `data/precincts.geo.json`. |
| `scripts/fetch_census.ps1` | Downloads the Census boundary files (including 2024 CD119) into `data/raw/` (skips existing files unless `-Force` is passed). |
| `scripts/fetch_precincts.ps1` | Downloads official MN (LCC-GIS) and NC (NCSBE) voting precinct shapefiles into `data/raw/`. |
| `scripts/build_geo.py` | Builds the district (2026 & 2024) and basemap GeoJSON files from `data/raw/`. |
| `scripts/preview.py` | Local HTTP preview server with a lightweight `dash` shim for viewing `story/index.html` in a browser. |
| `scripts/requirements.txt` | Python packages for the build scripts. |
| `data/raw/` | Raw downloads (Census shapefiles, state/county election results, and Miami-Dade precincts), one folder per source. Not edited. |

## Previewing locally

```powershell
python -I scripts\preview.py
```

Opens a local server at `http://127.0.0.1:8000` wrapping `story/index.html` with D3 and a minimal `dash` runtime reading from `data/`.

## Rebuilding the maps

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_census.ps1
python -m venv .venv
.venv\Scripts\python -m pip install -r scripts\requirements.txt
.venv\Scripts\python -I scripts\build_geo.py .
```

Then the county results (after the results downloads below are in `data/raw/`):

```powershell
.venv\Scripts\python -I scripts\build_results.py .
```

It logs each district's totals, which should match `data/races.csv` (North Carolina's Nov 14 file
gives NC-5's Hubbard one vote more than the final count).

`build_geo.py` logs which counties each district covers. That log is the check that these are the
2026 lines: NC-3 should include Greene, Lenoir, Wayne and Wilson counties (added in North Carolina's
October 2025 map), and TN-4 should reach into Davidson County (Tennessee's May 2026 map).

## How the boundaries were made

- Source: U.S. Census Bureau TIGER/Line 2026, 120th Congressional Districts (released Nov 9, 2026),
  which reflect the mid-decade maps used in this election.
- Each district is clipped to the Census cartographic boundary for its state (2024, 1:500k) so open
  water is removed, then simplified to about 40 m.
- County outlines (2024, 1:500k) are simplified to about 250 m and kept only near the districts.
- State outlines (2024, 1:20m) are simplified to about 2 km and used only for the national view.

## How the numbers were chosen

- Ranking is by the winner's lead as a share of all votes cast, so MN-1 (324 of 326,197 votes) ranks
  above NC-3 (258 votes) and TN-4 (280 votes), whose totals are smaller.
- `margin_pts` is the gap between the two candidates' reported vote shares, rounded to 0.1.
- MN-1 is certified but in a recount that begins Nov 30, 2026. When it ends, update `data/races.csv`
  (including setting `recount_pending` to `no` and updating `status`) and update the MN-1 and
  "What comes next" prose in `story/index.html`.

## County results: where they come from

| District | File in `data/raw/` | Source |
|---|---|---|
| MN-1 | `mn_sos_20261103_allracesbyprecinct/allracesbyprecinct.txt` | https://electionresultsfiles.sos.mn.gov/20261103/allracesbyprecinct.txt (Minnesota SOS, by precinct; county ID n is county FIPS 2n-1) |
| NC-3, NC-5 | `ncsbe_results_pct_20261103/results_pct_20261103.txt` | https://s3.amazonaws.com/dl.ncsbe.gov/ENRS/2026_11_03/results_pct_20261103.zip (NC State Board of Elections, by precinct, dated Nov 14) |
| TN-4 | `tn_sos_tn4/TN04.csv` | Tennessee Secretary of State county breakdown for U.S. House District 4 (https://www.elections.tn.gov/county-breakdown/United%20States%20House%20of%20Representatives%20District%204), saved by hand on Nov 24, 2026 because the site refuses automated downloads. All four candidates; totals match the certified result. |
| FL-27 | `miamidade_results_4087/` | Not used yet. Miami-Dade's precinct export (election 4087) leaves out CD-27, which went to a recount; the recount certificate is saved there. `miamidade_precincts/precincts.geojson` holds the county's precinct boundaries (ArcGIS layer `Precinct_gdb`, 757 precincts) for when precinct results appear. |

## Sources

- MN-1: Call the Map, https://www.callthemap.com/results/house/mn-01 ; Minnesota Secretary of State,
  https://www.sos.mn.gov/about-the-office/news-room/state-canvassing-board-certifies-results-of-the-2026-general-election/
- NC-3, NC-5, FL-27: 99chambers, https://99chambers.app/elections/2026-general/house
- TN-4: Tennessee Firefly, https://tnfirefly.com/results/november-2026-general/us-house-4 ;
  Tennessee Lookout, https://tennesseelookout.com/2026/11/16/desjarlais-concedes-tennessee-4th-congressional-district-to-democrat-victoria-broderick/
- Redistricting background: NPR (North Carolina, Oct 2025), AP via WUSF (Florida, Apr 2026),
  AP via PBS (Tennessee, May 2026).
