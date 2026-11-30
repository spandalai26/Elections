# AGENTS.md — `2026-closest-house-races`

Instructions, directory layout, data schemas, and constraints for AI coding agents working inside `2026-closest-house-races/`. See the repository root `../AGENTS.md` for shared monorepo and GitHub Pages rules.

---

## 1. Project Overview & Dual-Runtime Requirement

An interactive scrollytelling map story about the five closest U.S. House races of the November 3, 2026 midterms (`MN-1`, `NC-3`, `NC-5`, `TN-4`, `FL-27`).

### Dual-Runtime Requirement (Critical)
This story must function seamlessly in two environments:
1. **GitHub Pages (Static Web):** `index.html` acts as a lightweight shim that loads D3 v7, injects `story/index.html`, and fetches local `data/*` assets via relative paths.
2. **Claude Artifact Runtime:** `story/index.html` must remain a self-contained fragment (using the `dash` runtime and `--color-*` / `--cds-*` tokens) that renders cleanly inside an isolated iframe/artifact without breaking when optional layers are unavailable.

---

## 2. Directory Tree

```text
2026-closest-house-races/
├── AGENTS.md                                       # Project-specific agent instructions
├── README.md                                       # Methodology, sources, and rebuild guide
├── index.html                                      # GitHub Pages entry point (D3 CDN + static dash shim)
├── story/
│   └── index.html                                  # Core scroll story fragment (HTML, CSS, D3 maps & inline charts)
├── data/
│   ├── races.csv                                   # District-level 2026 results + 2024 House benchmarks
│   ├── places.csv                                  # Reference town/city labels (lat/lon)
│   ├── county_results.csv                          # Aggregated county/county-part votes & circle centroids
│   ├── county_results.json                         # Same rows + embedded build_results.py metadata for artifact runtime
│   ├── districts.geo.json                          # 2026 (120th Congress) district boundaries (clockwise rings)
│   ├── districts_2024.geo.json                     # 2024 (119th Congress) district boundaries for redistricting overlay
│   ├── basemap.geo.json                            # U.S. state outlines (layer="state") & nearby counties (layer="county")
│   ├── precincts.geo.json                          # Precinct polygons + vote tallies for MN-1, NC-3, NC-5
│   └── raw/                                        # Downloaded raw archives (mostly gitignored; 3 archival files tracked)
│       ├── tn_sos_tn4/
│       │   ├── TN04.csv                            # Tracked: hand-saved TN SOS county breakdown
│       │   └── SOURCE.txt                          # Tracked: TN-4 provenance notes
│       └── miamidade_results_4087/
│           └── fl27-recount-certificate.pdf        # Tracked: official Miami-Dade Canvassing Board certificate
└── scripts/
    ├── requirements.txt                            # Python ETL deps: pyshp>=3.0, shapely>=2.1, pyproj>=3.6
    ├── fetch_census.ps1                            # Downloads Census 2026 CD120, 2024 CD119, states & counties (curl.exe)
    ├── fetch_precincts.ps1                         # Downloads MN (LCC-GIS) & NC (NCSBE) precinct shapefiles (curl.exe)
    ├── build_geo.py                                # Builds districts.geo.json, districts_2024.geo.json, basemap.geo.json
    ├── build_results.py                            # Aggregates county parts, reconciles vs races.csv, writes county_results.*
    ├── build_precincts.py                          # Reprojects/joins MN-1, NC-3, NC-5 precincts -> precincts.geo.json
    └── preview.py                                  # Zero-dependency stdlib HTTP server for local static preview
```

---

## 3. Tech Stack & Strict Constraints

### Frontend & Visualization
* **Core:** HTML5, CSS3, and Vanilla JavaScript (ES6+).
* **Zero-Build / Zero-Framework Policy:** Do **not** introduce `npm`, `package.json`, bundlers (Webpack/Vite), or UI frameworks (React, Vue, Tailwind, etc.).
* **D3.js v7:** Loaded exclusively via jsDelivr CDN (`https://cdn.jsdelivr.net/npm/d3@7/dist/d3.min.js`). Used for `d3.geoAlbersUsa()`, `d3.interpolateZoom()`, `d3.geoDistance()`, `d3.csvParse()`, number formatting, and SVG/HTML rendering.
* **CSS Architecture:**
  * Use CSS Grid, Flexbox, and CSS Custom Properties (`--color-*`, `--cds-*`, `--dem`, `--rep`, `--other`).
  * Support automatic light and dark modes via `@media (prefers-color-scheme: dark)`.
  * Respect `@media (prefers-reduced-motion: reduce)` by disabling `d3.interpolateZoom()` camera flights and CSS transitions.
  * Maintain `@media print` rules (`print-color-adjust: exact`, visible `.cs-mini` maps with captions, scale bars, insets, and legends).
* **Browser APIs:** Rely on native `IntersectionObserver` (scrollytelling chapter triggers), `ResizeObserver` (responsive redraws), and `fetch()`.

### Data Layer & Geospatial Rules
* **GeoJSON Winding Order (CRITICAL):** `d3-geo` expects **clockwise** exterior ring winding order for spherical polygons (the opposite of the RFC 7946 counter-clockwise standard). Any newly generated or modified `.geo.json` files (`districts.geo.json`, `districts_2024.geo.json`, `basemap.geo.json`, `precincts.geo.json`) **must** apply `shapely.geometry.polygon.orient(p, sign=-1.0)`, or D3 will invert the polygons and fill the entire globe.
* **Tabular & Structured Data:** Keep `races.csv`, `places.csv`, `county_results.csv`, and `county_results.json` backward-compatible with existing `d3.csvParse` accessors and `scripts/build_results.py` reconciliation checks.

### Offline ETL & Local Dev Pipeline
* **Python Environment:** Always execute Python scripts using the local virtual environment in isolated mode (`.venv\Scripts\python.exe -I` or `python -I`). Because `-I` omits `scripts/` from `sys.path` and `county_results.json` embeds `build_results.py` verbatim, keep each script standalone without sibling module imports.
* **Approved Python Libraries:**
  * `pyshp >= 3.0` (reading Census/state ESRI Shapefiles)
  * `shapely >= 2.1` (shoreline clipping, intersections, topology-preserving simplification, precision snapping, centroids, and enforcing `d3-geo` ring orientation)
  * `pyproj >= 3.6` (reprojecting state CRS like MN UTM Zone 15N and NC State Plane Feet to WGS84 `EPSG:4326`)
* **Data Fetching:** PowerShell scripts (`fetch_census.ps1`, `fetch_precincts.ps1`) use `curl.exe` with atomic `.tmp` downloads and `-Force` skip-if-exists checks. Do not replace `curl.exe` with `Invoke-WebRequest`.
* **Local Preview:** Run `python -I 2026-closest-house-races\scripts\preview.py` to test local `fetch()` requests and relative paths.

---

## 4. Data Schema Definitions

All CSV files use UTF-8 encoding with LF (`\n`) line endings.

### `data/races.csv` (23 columns)
One row per featured House race, ordered by `rank` (ascending margin as a share of `total_votes`).

| Column | Type / Format | Description |
|---|---|---|
| `rank` | integer (`1`–`5`) | Rank by winner's margin as a share of all votes cast |
| `district` | string (`MN-1`, `NC-3`, …) | Primary key joining GeoJSONs, county results, and HTML `data-district` / `data-where` bindings |
| `state_name` | string | Full state name (e.g., `Minnesota`) |
| `winner` | string | Winner's display name (may include `Rep.` prefix) |
| `winner_party` | enum (`D`, `R`) | Winning party code |
| `winner_votes` | integer | Winner's total votes |
| `winner_pct` | float (1 decimal) | Winner's vote share (0–100) |
| `runner_up` | string | Runner-up's display name |
| `runner_up_party` | enum (`D`, `R`) | Runner-up party code |
| `runner_up_votes` | integer | Runner-up's total votes |
| `runner_up_pct` | float (1 decimal) | Runner-up's vote share (0–100) |
| `vote_margin` | integer | `winner_votes - runner_up_votes` |
| `margin_pts` | float (1 decimal) | Gap between reported candidate vote shares |
| `total_votes` | integer | All valid votes cast in the race (including third-party/write-ins) |
| `other_candidate` | string (optional) | Third-party/write-in label (blank when two-candidate only) |
| `other_pct` | float (optional) | Third-party/write-in vote share (blank when none) |
| `outcome` | enum (`Flip`, `Hold`) | Party control result used by `dash.calc('totals')` |
| `recount_pending` | enum (`yes`, `no`) | Explicit flag driving `"leads"` vs `"won"` tooltip wording |
| `status` | string | Human-readable certification/recount status |
| `prev_2024_margin_r` | float (1 decimal) | Signed 2024 House margin in percentage points (`+` = R lead, `-` = D lead) |
| `prev_2024_contested_d` | enum (`yes`, `no`) | Whether a Democrat ran in 2024 (`no` for `NC-3`) |
| `prev_2024_note` | string | Brief redistricting/rematch context for shift-arrow labels |
| `source_url` | URL | Primary reporting/certification URL |

### `data/places.csv` (4 columns)
Reference cities and towns plotted on close-up district maps.

| Column | Type / Format | Description |
|---|---|---|
| `name` | string | City or town label |
| `state` | string (2-letter) | USPS state abbreviation (`FL`, `MN`, `NC`, `TN`) |
| `lat` | float (WGS84) | Latitude in decimal degrees |
| `lon` | float (WGS84) | Longitude in decimal degrees |

### `data/county_results.csv` & `data/county_results.json` (11 columns)
One row per county (or county portion inside a split district) for districts with county breakdowns (`MN-1`, `NC-3`, `NC-5`, `TN-4`). Generated by `scripts/build_results.py`.

| Column | Type / Format | Description |
|---|---|---|
| `district` | string | District code (`MN-1`, `NC-3`, `NC-5`, `TN-4`) |
| `county` | string | Census county `NAME` (without `"County"` suffix) |
| `county_fips` | string (5-digit) | State + county FIPS `GEOID` (e.g., `27109`) |
| `whole_county` | enum (`yes`, `no`) | `yes` if `> 98%` of county land area lies inside the district |
| `dem_votes` | integer | Democratic (or MN DFL) votes in this county part |
| `rep_votes` | integer | Republican votes in this county part |
| `other_votes` | integer | Third-party and write-in votes in this county part |
| `total_votes` | integer | `dem_votes + rep_votes + other_votes` |
| `lat` | float (4 decimals) | Interior centroid/representative-point latitude (WGS84) |
| `lon` | float (4 decimals) | Interior centroid/representative-point longitude (WGS84) |
| `source` | URL | State election results source URL |

`county_results.json` wraps these exact records as `{"rows": [...], "meta": [...]}` where `meta[0]` stores the current source of `scripts/build_results.py`.

### GeoJSON Feature Properties (`.geo.json`)
All four GeoJSON files use WGS84 (`EPSG:4326`), 4-decimal coordinate precision (`set_precision(..., 1e-4)`), and **clockwise** exterior rings (`orient(p, sign=-1.0)`):
* `districts.geo.json`: `district`, `state`, `state_name`, `geoid`, `congress`, `land_sq_mi`
* `districts_2024.geo.json`: `district`, `state`, `state_name`, `geoid`, `congress`, `land_sq_mi`, `redrawn` (boolean)
* `basemap.geo.json`:
  * States (`layer: "state"`): `layer`, `name`, `abbr`
  * Counties (`layer: "county"`): `layer`, `name`, `state`
* `precincts.geo.json` (compact keys for file size): `d` (district), `c` (county), `n` (precinct name), `dem`, `rep`, `oth`, `tot`

---

## 5. Coding Conventions & Verification Checklist

1. **Responsive Redraws:** Never hardcode SVG widths/heights. Attach a `ResizeObserver` to map containers and recalculate projection/view bounds dynamically.
2. **Coordinate Precision:** Snap GeoJSON coordinates to 4 decimal places (`DECIMALS = 4`, ~11m precision) via `shapely.set_precision()` before filtering zero-area polygons and orienting rings.
3. **Defensive Data Loading:** In `story/index.html`, optional layers (`county_results`, `districts_2024`, `precincts`) must degrade cleanly without blocking the core map.
4. **Before finishing a task:**
   - [ ] No `node_modules`, `package.json`, or minified bundles added.
   - [ ] Any modified `.geo.json` has `0` degenerate rings, `0` zero-area rings, and clockwise exterior winding (`orient(..., sign=-1.0)`).
   - [ ] `node --check` passes on inline `<script>` blocks in `story/index.html` and `index.html`, and `py_compile` passes on modified Python scripts.
   - [ ] New UI elements use CSS custom properties, support light/dark mode, reduced motion, print, and keyboard focus.
