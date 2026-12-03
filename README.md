# Elections

Data journalism, interactive maps, and analysis of U.S. elections.

Live site (GitHub Pages): https://spandalai26.github.io/Elections/

## Projects

| Project | Live Page | Description |
|---|---|---|
| [`florida-2026`](florida-2026/) | [View story](https://spandalai26.github.io/Elections/florida-2026/) | Counterfactual analysis rerunning Florida's 2026 U.S. House, Senate, and Governor votes on the 2022 congressional lines, with paired district maps, uniform-swing curves, and Monte Carlo simulations. |
| [`2026-closest-house-races`](2026-closest-house-races/) | [View story](https://spandalai26.github.io/Elections/2026-closest-house-races/) | Interactive scroll story mapping the five closest U.S. House races of the November 3, 2026 midterms (MN-1, NC-3, NC-5, TN-4, FL-27) using 2026 Census 120th Congress boundaries and county-level results. |
| [`new-jersey`](new-jersey/) | [Two Blue Waves](https://spandalai26.github.io/Elections/new-jersey/docs/) · [The Lakewood Split](https://spandalai26.github.io/Elections/new-jersey/docs/lakewood-split.html) | County-level and 418-precinct analysis of New Jersey's 2024–2026 blue shift across all 21 counties ("Two Blue Waves, Not One" and "The Lakewood Split") against 2017–2025 certified baselines. |

## Previewing locally

From any project subfolder (for example, `2026-closest-house-races`):

```powershell
python -I 2026-closest-house-races\scripts\preview.py
```

Then open `http://127.0.0.1:8000` in your browser.
