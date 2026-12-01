# AGENTS.md

Monorepo-level instructions for AI coding agents working in the `spandalai26/Elections` repository.

---

## 1. Repository Overview

`spandalai26/Elections` is a multi-project static web monorepo of U.S. election data journalism, maps, and modeling analyses, hosted directly on **GitHub Pages** from the `main` branch root (`https://spandalai26.github.io/Elections/`) with `.nojekyll` enabled and **no CI/CD build step**.

Each election story lives in its own top-level project subfolder with its own `AGENTS.md` defining its specific stack, schemas, and build pipeline. **Always read the target project's `AGENTS.md` before modifying files inside it.**

---

## 2. Top-Level Directory Tree

```text
Elections/
├── AGENTS.md                        # Monorepo-level agent rules (this file)
├── README.md                        # Repository overview & project index
├── index.html                       # GitHub Pages hub landing page linking to all projects
├── .gitignore                       # Ignores .venv/, caches, and large raw geospatial/election dumps
├── .nojekyll                        # Required marker disabling Jekyll processing on GitHub Pages
├── 2026-closest-house-races/        # Interactive D3 scroll story of the 5 closest 2026 House races
│   └── AGENTS.md                    # Stack, scripts, GeoJSON winding rules & CSV schemas
├── florida-2026/                    # Florida 2026 redistricting counterfactual pipeline & inline-SVG story
│   └── AGENTS.md                    # Python modeling CLI, EPSG:3086 rules, pytest & build_story.py
└── new-jersey/                      # New Jersey 2026 county election analysis & ingestion pipeline
    └── AGENTS.md                    # NJ DOS / Clarity ENR / county PDF parsers, FIPS conventions & pytest
```

---

## 3. Shared Monorepo Rules

1. **Zero-Build Static Hosting:** Do **not** introduce `npm`, `package.json`, Node bundlers, or GitHub Actions build pipelines. Published pages must be commit-ready static HTML/CSS/JS/data assets served directly from `main`.
2. **Keep `.nojekyll` Intact:** Never delete `.nojekyll` at the repository root.
3. **Project Scoping:** Keep each project's data, scripts, virtual environment (`.venv/`), and frontend assets strictly inside its own subfolder. Do not mix conventions across projects (for example, `2026-closest-house-races/` uses D3 v7 via CDN, whereas `florida-2026/` explicitly forbids D3 and uses hand-rolled inline SVG).
4. **Raw Data Hygiene:** Never commit `.venv/`, Python caches, or large re-downloadable Census/state archives (`.zip`, `.shp`, raw precinct dumps). Only commit small archival files explicitly un-ignored in `.gitignore`.
5. **Adding a New Project:** Create a new lowercase hyphenated folder at the repo root with its own `index.html`, `README.md`, and `AGENTS.md`, and add a card/row linking to `./<project-folder>/` in the root `index.html` and `README.md`.
