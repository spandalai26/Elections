"""Build county-level House results for the story's vote-sized circles.

    python -I scripts/build_results.py <project root>

Needs `pyshp` and `shapely` (see scripts/requirements.txt) and the downloads in data/raw/.

For each district, it adds up the votes in every county (or the part of a county inside the
district) and places a point inside that county part. FL-27 lies inside one county, and its
precinct results were not available, so it is left out.

Inputs (all in data/raw/)
  mn_sos_20261103_allracesbyprecinct/allracesbyprecinct.txt   MN-1, by precinct (MN Secretary of State)
  ncsbe_results_pct_20261103/results_pct_20261103.txt         NC-3, NC-5, by precinct (NC State Board of Elections)
  tn_sos_tn4/TN04.csv                                          TN-4, by county (Tennessee Secretary of State, saved by hand)
  tl_2026_*_cd120, cb_2024_us_county_500k, cb_2024_us_state_500k  shapes

Writes
  data/county_results.csv   one row per county part, for review
  data/county_results.json  the same rows plus this script's code, for the artifact
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import shapefile
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

log = logging.getLogger("build_results")

DISTRICTS: dict[str, tuple[str, str]] = {  # label -> (state FIPS, district number)
    "MN-1": ("27", "01"),
    "NC-3": ("37", "03"),
    "NC-5": ("37", "05"),
    "TN-4": ("47", "04"),
}
SOURCES: dict[str, str] = {
    "MN-1": "https://electionresultsfiles.sos.mn.gov/20261103/allracesbyprecinct.txt",
    "NC-3": "https://s3.amazonaws.com/dl.ncsbe.gov/ENRS/2026_11_03/results_pct_20261103.zip",
    "NC-5": "https://s3.amazonaws.com/dl.ncsbe.gov/ENRS/2026_11_03/results_pct_20261103.zip",
    "TN-4": "https://www.elections.tn.gov/county-breakdown/United%20States%20House%20of%20Representatives%20District%204",
}
# Documented vote differences vs data/races.csv (Nov 14 NC precinct export gives NC-5's Hubbard +1 vote)
KNOWN_VOTE_DIFFS: dict[str, int] = {"NC-5": 1}

Tally = dict[str, int]  # "dem", "rep", "other"


def polygons_only(geom: BaseGeometry) -> BaseGeometry:
    """Keep only non-empty polygon parts so shared-boundary lines do not count as overlaps."""
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else Polygon()
    if isinstance(geom, MultiPolygon):
        parts = [p for p in geom.geoms if p.area > 0]
        return unary_union(parts) if parts else Polygon()
    parts = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0]
    return unary_union(parts) if parts else Polygon()


def read_shapes(path: Path, include_states: set[str] | None = None) -> list[tuple[dict[str, Any], BaseGeometry]]:
    reader = shapefile.Reader(str(path))
    names = [f[0] for f in reader.fields[1:]]
    out: list[tuple[dict[str, Any], BaseGeometry]] = []
    for sr in reader.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        if include_states is not None and rec.get("STATEFP") not in include_states:
            continue
        geom = shape(sr.shape.__geo_interface__)
        out.append((rec, geom if geom.is_valid else geom.buffer(0)))
    return out


def mn_by_county(path: Path) -> dict[str, Tally]:
    """MN SOS file: State;CountyID;Precinct;OfficeID;Office;District;CandOrder;Cand;Suffix;Inc;Party;...;Votes;Pct;Total.
    County IDs are 1-87 in alphabetical order, so the county FIPS code is 2 * ID - 1."""
    out: dict[str, Tally] = defaultdict(lambda: {"dem": 0, "rep": 0, "other": 0})
    with path.open(encoding="latin-1") as f:
        for line in f:
            p = line.rstrip("\r\n").split(";")
            if len(p) < 16 or p[4] != "U.S. Representative District 1":
                continue
            fips = "27" + f"{2 * int(p[1]) - 1:03d}"
            key = {"DFL": "dem", "R": "rep"}.get(p[10], "other")
            out[fips][key] += int(p[13])
    return out


def nc_by_county(
    path: Path,
    contests: dict[str, str],
    names_to_fips: dict[str, str],
) -> dict[str, dict[str, Tally]]:
    """Parse multiple NC contests in a single pass over the statewide precinct file."""
    out: dict[str, dict[str, Tally]] = {
        label: defaultdict(lambda: {"dem": 0, "rep": 0, "other": 0})
        for label in contests.values()
    }
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            label = contests.get(row["Contest Name"])
            if not label:
                continue
            key = {"DEM": "dem", "REP": "rep"}.get(row["Choice Party"], "other")
            out[label][names_to_fips[row["County"].strip().upper()]][key] += int(row["Total Votes"])
    return out


def tn_by_county(path: Path, names_to_fips: dict[str, str]) -> dict[str, Tally]:
    """Tennessee SOS county breakdown, saved as CSV: a row naming each county, then a
    "Candidate,Party,Votes,..." header, then one row per candidate (with or without a leading blank column)."""
    out: dict[str, Tally] = defaultdict(lambda: {"dem": 0, "rep": 0, "other": 0})
    county: str | None = None
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            cells = [c.strip() for c in row]
            if cells and not cells[0]:
                cells = cells[1:]
            cells += [""] * 3
            name, party, votes = cells[0], cells[1], cells[2]
            if name and not party and not votes:
                county = name
                continue
            if not county or name == "Candidate" or not votes:
                continue
            key = {"Democratic": "dem", "Republican": "rep"}.get(party, "other")
            out[names_to_fips[county.upper()]][key] += int(votes.replace(",", ""))
    return out


def reconcile_races(races_path: Path, district_sums: dict[str, Tally]) -> None:
    """Verify aggregated county totals match data/races.csv within documented tolerances."""
    if not races_path.exists():
        log.warning("skipping reconciliation: %s not found", races_path)
        return
    with races_path.open(encoding="utf-8", newline="") as f:
        races = {r["district"]: r for r in csv.DictReader(f)}
    for label, sums in district_sums.items():
        race = races.get(label)
        if not race:
            raise SystemExit(f"{label}: missing from {races_path.name}")
        expected = {
            race["winner_party"]: int(race["winner_votes"]),
            race["runner_up_party"]: int(race["runner_up_votes"]),
        }
        d_diff = abs(sums["dem"] - expected["D"])
        r_diff = abs(sums["rep"] - expected["R"])
        allowed = KNOWN_VOTE_DIFFS.get(label, 0)
        if (sums["dem"] > sums["rep"]) != (expected["D"] > expected["R"]):
            raise SystemExit(f"{label}: aggregated leader disagrees with {races_path.name}")
        if max(d_diff, r_diff) > allowed:
            raise SystemExit(
                f"{label}: vote mismatch vs {races_path.name} "
                f"(D {sums['dem']} vs {expected['D']}, R {sums['rep']} vs {expected['R']})"
            )
        if d_diff or r_diff:
            log.warning(
                "%s: known diff vs %s (D %+d, R %+d)",
                label, races_path.name, sums["dem"] - expected["D"], sums["rep"] - expected["R"],
            )


def main(root: Path) -> None:
    raw = root / "data" / "raw"
    target_states = {state for state, _ in DISTRICTS.values()}
    counties = read_shapes(
        raw / "cb_2024_us_county_500k" / "cb_2024_us_county_500k.shp",
        include_states=target_states,
    )
    county_geom = {rec["GEOID"]: g for rec, g in counties}
    county_name = {rec["GEOID"]: rec["NAME"] for rec, _ in counties}
    land = {
        rec["STATEFP"]: g
        for rec, g in read_shapes(
            raw / "cb_2024_us_state_500k" / "cb_2024_us_state_500k.shp",
            include_states=target_states,
        )
    }

    def fips_by_name(state: str) -> dict[str, str]:
        return {rec["NAME"].upper(): rec["GEOID"] for rec, _ in counties if rec["STATEFP"] == state}

    nc_tallies = nc_by_county(
        raw / "ncsbe_results_pct_20261103" / "results_pct_20261103.txt",
        {
            "US HOUSE OF REPRESENTATIVES DISTRICT 03": "NC-3",
            "US HOUSE OF REPRESENTATIVES DISTRICT 05": "NC-5",
        },
        fips_by_name("37"),
    )
    tallies: dict[str, dict[str, Tally]] = {
        "MN-1": mn_by_county(raw / "mn_sos_20261103_allracesbyprecinct" / "allracesbyprecinct.txt"),
        "NC-3": nc_tallies["NC-3"],
        "NC-5": nc_tallies["NC-5"],
        "TN-4": tn_by_county(raw / "tn_sos_tn4" / "TN04.csv", fips_by_name("47")),
    }

    state_cd_shapes: dict[str, list[tuple[dict[str, Any], BaseGeometry]]] = {}
    rows: list[dict[str, Any]] = []
    district_sums: dict[str, Tally] = {}
    for label, (state, num) in DISTRICTS.items():
        if not tallies[label]:
            raise SystemExit(f"{label}: no county vote totals parsed")
        shp = raw / f"tl_2026_{state}_cd120" / f"tl_2026_{state}_cd120.shp"
        if state not in state_cd_shapes:
            state_cd_shapes[state] = read_shapes(shp)
        raw_district = next((g for rec, g in state_cd_shapes[state] if rec["CD120FP"] == num), None)
        if raw_district is None:
            raise SystemExit(f"{label}: district {num} not found in {shp.name}")
        district = polygons_only(raw_district.intersection(land[state]))
        sums = {"dem": 0, "rep": 0, "other": 0}
        for fips, t in sorted(tallies[label].items(), key=lambda kv: county_name[kv[0]]):
            part = polygons_only(county_geom[fips].intersection(district))
            if part.is_empty or part.area == 0:
                raise SystemExit(f"{label}: {county_name[fips]} County has votes but does not overlap the district")
            pt = part.centroid if part.contains(part.centroid) else part.representative_point()
            share = part.area / county_geom[fips].area
            total = t["dem"] + t["rep"] + t["other"]
            for k in sums:
                sums[k] += t[k]
            rows.append({
                "district": label,
                "county": county_name[fips],
                "county_fips": fips,
                "whole_county": "yes" if share > 0.98 else "no",
                "dem_votes": t["dem"],
                "rep_votes": t["rep"],
                "other_votes": t["other"],
                "total_votes": total,
                "lat": round(pt.y, 4),
                "lon": round(pt.x, 4),
                "source": SOURCES[label],
            })
        if sum(sums.values()) == 0:
            raise SystemExit(f"{label}: parsed 0 total votes")
        district_sums[label] = sums
        log.info("%s: %d counties; D %s, R %s, other %s", label, len(tallies[label]),
                 f"{sums['dem']:,}", f"{sums['rep']:,}", f"{sums['other']:,}")

    reconcile_races(root / "data" / "races.csv", district_sums)
    if not rows:
        raise SystemExit("no county rows produced")

    out_csv = root / "data" / "county_results.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    meta = [
        {"label": "build_results.py", "value": Path(__file__).read_text(encoding="utf-8"), "type": "code", "lang": "python"},
        {"label": "Inputs", "value": "; ".join(sorted(set(SOURCES.values())))},
    ]
    (root / "data" / "county_results.json").write_text(
        json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("wrote %d county rows", len(rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
