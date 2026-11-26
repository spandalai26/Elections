"""Build precinct-level GeoJSON for MN-1, NC-3, and NC-5.

    python -I scripts/build_precincts.py <project root>

Needs `pyshp`, `shapely`, and `pyproj` (see scripts/requirements.txt) plus the
downloads in data/raw/ (from fetch_census.ps1, fetch_precincts.ps1, and the
state election result files).

Writes
  data/precincts.geo.json  Precinct polygons with vote tallies for MN-1, NC-3,
                           and NC-5, reprojected to WGS84, lightly simplified,
                           and oriented clockwise for d3-geo.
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
from pyproj import CRS, Transformer
from shapely import set_precision
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import transform as shp_transform
from shapely.ops import unary_union

log = logging.getLogger("build_precincts")

SIMPLIFY_TOL = 0.0006  # degrees (~60 m), keeps file compact for web delivery
DECIMALS = 4
Tally = dict[str, int]


def polygons_only(geom: BaseGeometry) -> BaseGeometry:
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else Polygon()
    if isinstance(geom, MultiPolygon):
        parts = [p for p in geom.geoms if p.area > 0]
        return unary_union(parts) if parts else Polygon()
    parts = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0]
    return unary_union(parts) if parts else Polygon()


def d3_ready(geom: BaseGeometry) -> BaseGeometry:
    if isinstance(geom, Polygon):
        return orient(geom, sign=-1.0)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([orient(p, sign=-1.0) for p in geom.geoms])
    return geom


def rounded(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, DECIMALS)
    if isinstance(obj, (list, tuple)):
        return [rounded(v) for v in obj]
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    return obj


def make_feature(props: dict[str, Any], geom: BaseGeometry) -> dict[str, Any] | None:
    clean = polygons_only(set_precision(geom.simplify(SIMPLIFY_TOL, preserve_topology=True), 10 ** -DECIMALS))
    if clean.is_empty or clean.area == 0:
        return None
    return {"type": "Feature", "properties": props, "geometry": rounded(mapping(d3_ready(clean)))}


def load_district_geom(raw: Path, state_fips: str, cd_num: str) -> BaseGeometry:
    shp = raw / f"tl_2026_{state_fips}_cd120" / f"tl_2026_{state_fips}_cd120.shp"
    reader = shapefile.Reader(str(shp))
    names = [f[0] for f in reader.fields[1:]]
    for sr in reader.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        if rec["CD120FP"] == cd_num:
            g = shape(sr.shape.__geo_interface__)
            return g if g.is_valid else g.buffer(0)
    raise SystemExit(f"district {state_fips}-{cd_num} not found")


def build_mn1(raw: Path) -> list[dict[str, Any]]:
    votes: dict[tuple[int, str], Tally] = defaultdict(lambda: {"dem": 0, "rep": 0, "other": 0})
    with (raw / "mn_sos_20261103_allracesbyprecinct" / "allracesbyprecinct.txt").open(encoding="latin-1") as f:
        for line in f:
            p = line.rstrip("\r\n").split(";")
            if len(p) < 16 or p[4] != "U.S. Representative District 1":
                continue
            key = (int(p[1]), p[2].strip().lstrip("0") or "0")
            party = {"DFL": "dem", "R": "rep"}.get(p[10], "other")
            votes[key][party] += int(p[13])

    shp_dir = raw / "mn_precincts"
    shp_path = shp_dir / "vtd2024general.shp"
    src_crs = CRS.from_wkt(shp_path.with_suffix(".prj").read_text(encoding="utf-8"))
    to_wgs = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True).transform

    reader = shapefile.Reader(str(shp_path))
    names = [f[0] for f in reader.fields[1:]]
    features: list[dict[str, Any]] = []
    matched_votes = 0
    for sr in reader.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        cty_raw = str(rec.get("COUNTYCODE", "")).strip()
        pct_raw = str(rec.get("PCTCODE", "")).strip()
        if not cty_raw or not pct_raw:
            continue
        k = (int(cty_raw), pct_raw.lstrip("0") or "0")
        t = votes.get(k)
        if not t:
            continue
        geom = shape(sr.shape.__geo_interface__)
        if not geom.is_valid:
            geom = geom.buffer(0)
        geom_wgs = shp_transform(to_wgs, geom)
        tot = t["dem"] + t["rep"] + t["other"]
        matched_votes += tot
        feat = make_feature({
            "d": "MN-1",
            "c": str(rec.get("COUNTYNAME", "")).strip(),
            "n": str(rec.get("PCTNAME", "")).strip(),
            "dem": t["dem"],
            "rep": t["rep"],
            "oth": t["other"],
            "tot": tot,
        }, geom_wgs)
        if feat:
            features.append(feat)
    total_votes = sum(sum(v.values()) for v in votes.values())
    log.info("MN-1: %d/%d precincts matched (%s/%s votes, %.1f%%)",
             len(features), len(votes), f"{matched_votes:,}", f"{total_votes:,}",
             100 * matched_votes / max(1, total_votes))
    return features


def build_nc(raw: Path) -> list[dict[str, Any]]:
    contests = {
        "US HOUSE OF REPRESENTATIVES DISTRICT 03": "NC-3",
        "US HOUSE OF REPRESENTATIVES DISTRICT 05": "NC-5",
    }
    votes: dict[str, dict[tuple[str, str], Tally]] = {
        label: defaultdict(lambda: {"dem": 0, "rep": 0, "other": 0})
        for label in contests.values()
    }
    totals_all: dict[str, int] = defaultdict(int)
    with (raw / "ncsbe_results_pct_20261103" / "results_pct_20261103.txt").open(
        encoding="utf-8", errors="replace", newline=""
    ) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            label = contests.get(row["Contest Name"])
            if not label:
                continue
            tv = int(row["Total Votes"])
            totals_all[label] += tv
            if row["Real Precinct"] != "Y":
                continue
            k = (row["County"].strip().upper(), row["Precinct"].strip().upper())
            party = {"DEM": "dem", "REP": "rep"}.get(row["Choice Party"], "other")
            votes[label][k][party] += tv

    nc_dir = raw / "nc_precincts"
    shp_candidates = sorted(nc_dir.glob("SBE_PRECINCTS_*.shp"))
    if not shp_candidates:
        raise SystemExit(f"no SBE_PRECINCTS_*.shp found in {nc_dir}")
    shp_path = shp_candidates[-1]
    src_crs = CRS.from_wkt(shp_path.with_suffix(".prj").read_text(encoding="utf-8"))
    to_wgs = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True).transform

    district_geoms = {
        "NC-3": load_district_geom(raw, "37", "03"),
        "NC-5": load_district_geom(raw, "37", "05"),
    }

    reader = shapefile.Reader(str(shp_path))
    names = [f[0] for f in reader.fields[1:]]
    features: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    matched_votes: dict[str, int] = defaultdict(int)

    for sr in reader.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        cty = str(rec.get("county_nam", "")).strip().upper()
        pid = str(rec.get("prec_id", "")).strip().upper()
        alt = str(rec.get("of_prec_id", "")).strip().upper()
        desc = str(rec.get("enr_desc", "")).strip()

        hits: list[tuple[str, Tally]] = []
        for label in ("NC-3", "NC-5"):
            t = votes[label].get((cty, pid)) or (votes[label].get((cty, alt)) if alt else None)
            if t:
                hits.append((label, t))
        if not hits:
            continue

        geom = shape(sr.shape.__geo_interface__)
        if not geom.is_valid:
            geom = geom.buffer(0)
        geom_wgs = shp_transform(to_wgs, geom)

        for label, t in hits:
            clipped = polygons_only(geom_wgs.intersection(district_geoms[label]))
            if clipped.is_empty or clipped.area == 0:
                clipped = geom_wgs
            tot = t["dem"] + t["rep"] + t["other"]
            feat = make_feature({
                "d": label,
                "c": cty.title(),
                "n": desc.title() if desc else pid,
                "dem": t["dem"],
                "rep": t["rep"],
                "oth": t["other"],
                "tot": tot,
            }, clipped)
            if feat:
                features.append(feat)
                counts[label] += 1
                matched_votes[label] += tot

    for label in ("NC-3", "NC-5"):
        log.info("%s: %d/%d geographic precincts (%s/%s total votes, %.1f%%)",
                 label, counts[label], len(votes[label]),
                 f"{matched_votes[label]:,}", f"{totals_all[label]:,}",
                 100 * matched_votes[label] / max(1, totals_all[label]))
    return features


def main(root: Path) -> None:
    raw = root / "data" / "raw"
    out_path = root / "data" / "precincts.geo.json"

    features = build_mn1(raw) + build_nc(raw)
    if not features:
        raise SystemExit("no precinct features produced")
    body = ",\n".join(json.dumps(f, separators=(",", ":")) for f in features)
    out_path.write_text('{"type":"FeatureCollection","features":[\n' + body + "\n]}\n", encoding="utf-8")
    log.info("wrote %s (%d features, %.0f KB)", out_path.name, len(features), out_path.stat().st_size / 1024)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
