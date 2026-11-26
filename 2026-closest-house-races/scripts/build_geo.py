"""Build the map files for the story from the Census downloads in data/raw/.

Run after scripts/fetch_census.ps1:

    python -I scripts/build_geo.py <project root>

Needs `pyshp` and `shapely` (see scripts/requirements.txt).

Writes
  data/districts.geo.json       The five districts, 2026 lines (120th Congress), clipped to
                                the shoreline and lightly simplified. (GeoJSON.)
  data/districts_2024.geo.json  The previous 2024 lines (119th Congress) for comparison on
                                redrawn districts (NC-3, TN-4, FL-27). (GeoJSON.)
  data/basemap.geo.json         Context shapes: every state (layer "state", for the national
                                view) and the counties around each district (layer "county",
                                for the close-up views). (GeoJSON.)

It also logs a check of each district against the counties it covers, so a reviewer
can confirm the 2025-2026 redraws (NC-3, TN-4, FL-27) are the new lines.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import shapefile
from shapely import set_precision
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

log = logging.getLogger("build_geo")

# (state FIPS, district number) -> label used on the page
TARGETS: dict[tuple[str, str], str] = {
    ("27", "01"): "MN-1",
    ("37", "03"): "NC-3",
    ("37", "05"): "NC-5",
    ("47", "04"): "TN-4",
    ("12", "27"): "FL-27",
}
STATE_ABBR: dict[str, str] = {"12": "FL", "27": "MN", "37": "NC", "47": "TN"}
STATE_NAME: dict[str, str] = {"12": "Florida", "27": "Minnesota", "37": "North Carolina", "47": "Tennessee"}

# Districts redrawn between the 119th (2024) and 120th (2026) Congresses
REDRAWN_DISTRICTS: set[str] = {"NC-3", "TN-4", "FL-27"}
DISTRICT_TOLERANCE = 0.0004  # degrees, about 40 m
COUNTY_TOLERANCE = 0.0025  # degrees, about 250 m
STATE_TOLERANCE = 0.02  # degrees, about 2 km (national view only)
CONTEXT_PAD = 0.45  # counties within the district's box grown by this share on each side
DECIMALS = 4  # about 11 m
SQ_M_PER_SQ_MI = 2_589_988.11
EXCLUDED_STATES = {"72", "60", "66", "69", "78"}  # territories: outside the Albers USA view


def read_shapes(
    path: Path,
    include_states: set[str] | None = None,
    exclude_states: set[str] | None = None,
) -> list[tuple[dict[str, Any], BaseGeometry]]:
    reader = shapefile.Reader(str(path))
    names = [f[0] for f in reader.fields[1:]]
    out: list[tuple[dict[str, Any], BaseGeometry]] = []
    for sr in reader.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        state = rec.get("STATEFP")
        if include_states is not None and state not in include_states:
            continue
        if exclude_states is not None and state in exclude_states:
            continue
        geom = shape(sr.shape.__geo_interface__)
        if not geom.is_valid:
            geom = geom.buffer(0)
        out.append((rec, geom))
    return out


def polygons_only(geom: BaseGeometry) -> BaseGeometry:
    """Keep only non-empty polygon parts (intersections or snapping can leave stray lines, points, or slivers)."""
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else Polygon()
    if isinstance(geom, MultiPolygon):
        parts = [p for p in geom.geoms if p.area > 0]
        return unary_union(parts) if parts else Polygon()
    parts = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0]
    return unary_union(parts) if parts else Polygon()


def d3_ready(geom: BaseGeometry) -> BaseGeometry:
    """d3-geo wants exterior rings clockwise and holes counter-clockwise."""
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


def feature(props: dict[str, Any], geom: BaseGeometry) -> dict[str, Any]:
    snapped = polygons_only(set_precision(geom, 10 ** -DECIMALS))
    return {"type": "Feature", "properties": props, "geometry": rounded(mapping(d3_ready(snapped)))}


def write_geojson(path: Path, features: list[dict[str, Any]]) -> None:
    body = ",\n".join(json.dumps(f, separators=(",", ":")) for f in features)
    path.write_text('{"type":"FeatureCollection","features":[\n' + body + "\n]}\n", encoding="utf-8")
    log.info("wrote %s (%d features, %.0f KB)", path.name, len(features), path.stat().st_size / 1024)


def grown_box(geom: BaseGeometry, pad: float) -> Polygon:
    minx, miny, maxx, maxy = geom.bounds
    dx, dy = (maxx - minx) * pad, (maxy - miny) * pad
    return Polygon([(minx - dx, miny - dy), (maxx + dx, miny - dy), (maxx + dx, maxy + dy), (minx - dx, maxy + dy)])


def main(root: Path) -> None:
    raw = root / "data" / "raw"
    out_dir = root / "data"
    target_states = {k[0] for k in TARGETS}

    states_500k = read_shapes(
        raw / "cb_2024_us_state_500k" / "cb_2024_us_state_500k.shp",
        include_states=target_states,
    )
    land_by_state = {rec["STATEFP"]: geom for rec, geom in states_500k}
    counties = read_shapes(
        raw / "cb_2024_us_county_500k" / "cb_2024_us_county_500k.shp",
        exclude_states=EXCLUDED_STATES,
    )
    counties_by_state: dict[str, list[tuple[dict[str, Any], BaseGeometry]]] = defaultdict(list)
    for rec, geom in counties:
        counties_by_state[rec["STATEFP"]].append((rec, geom))

    # Districts
    district_features: list[dict[str, Any]] = []
    district_geoms: dict[str, BaseGeometry] = {}
    for fips in sorted(target_states):
        for rec, geom in read_shapes(raw / f"tl_2026_{fips}_cd120" / f"tl_2026_{fips}_cd120.shp"):
            label = TARGETS.get((rec["STATEFP"], rec["CD120FP"]))
            if not label:
                continue
            land = polygons_only(geom.intersection(land_by_state[fips]))  # drop open water
            simple = land.simplify(DISTRICT_TOLERANCE, preserve_topology=True)
            district_geoms[label] = land
            district_features.append(feature({
                "district": label,
                "state": STATE_ABBR[fips],
                "state_name": STATE_NAME[fips],
                "geoid": rec["GEOID"],
                "congress": rec["CDSESSN"],
                "land_sq_mi": round(rec["ALAND"] / SQ_M_PER_SQ_MI),
            }, simple))
    order = list(TARGETS.values())
    district_features.sort(key=lambda f: order.index(f["properties"]["district"]))
    missing = set(order) - set(district_geoms)
    if missing:
        raise SystemExit(f"districts not found: {sorted(missing)}")
    write_geojson(out_dir / "districts.geo.json", district_features)

    # 2024 (119th Congress) lines for redistricting comparison
    cd119_path = raw / "cb_2024_us_cd119_500k" / "cb_2024_us_cd119_500k.shp"
    prev_geoms: dict[str, BaseGeometry] = {}
    if cd119_path.exists():
        prev_features: list[dict[str, Any]] = []
        for rec, geom in read_shapes(cd119_path, include_states=target_states):
            label = TARGETS.get((rec["STATEFP"], rec["CD119FP"]))
            if not label:
                continue
            fips = rec["STATEFP"]
            land = polygons_only(geom)
            simple = land.simplify(DISTRICT_TOLERANCE, preserve_topology=True)
            prev_geoms[label] = land
            prev_features.append(feature({
                "district": label,
                "state": STATE_ABBR[fips],
                "state_name": STATE_NAME[fips],
                "geoid": rec["GEOID"],
                "congress": rec["CDSESSN"],
                "land_sq_mi": round(rec["ALAND"] / SQ_M_PER_SQ_MI),
                "redrawn": label in REDRAWN_DISTRICTS,
            }, simple))
        prev_features.sort(key=lambda f: order.index(f["properties"]["district"]))
        write_geojson(out_dir / "districts_2024.geo.json", prev_features)
    else:
        log.warning("skipping districts_2024.geo.json: %s not found", cd119_path)

    # Check: which counties does each district cover, and how much of it?
    for label, geom in district_geoms.items():
        fips = next(k[0] for k, v in TARGETS.items() if v == label)
        shares: list[tuple[float, str]] = []
        for rec, cgeom in counties_by_state[fips]:
            if not cgeom.intersects(geom):
                continue
            inter = cgeom.intersection(geom).area
            if inter / cgeom.area >= 0.02:
                shares.append((inter / cgeom.area, rec["NAME"]))
        shares.sort(reverse=True)
        listed = ", ".join(f"{n} {s:.0%}" for s, n in shares)
        log.info("%s covers these counties (share of each county inside): %s", label, listed)

    # Basemap: states for the national view, counties around each district
    base: list[dict[str, Any]] = []
    states_20m = read_shapes(
        raw / "cb_2024_us_state_20m" / "cb_2024_us_state_20m.shp",
        exclude_states=EXCLUDED_STATES,
    )
    for rec, geom in sorted(states_20m, key=lambda x: x[0]["NAME"]):
        base.append(feature({"layer": "state", "name": rec["NAME"], "abbr": rec["STUSPS"]},
                            geom.simplify(STATE_TOLERANCE, preserve_topology=True)))

    boxes = unary_union(
        [grown_box(g, CONTEXT_PAD) for g in district_geoms.values()]
        + [grown_box(g, 0.15) for label, g in prev_geoms.items() if label in REDRAWN_DISTRICTS]
    )
    kept = 0
    for rec, geom in sorted(counties, key=lambda x: x[0]["GEOID"]):
        if not geom.intersects(boxes):
            continue
        base.append(feature({"layer": "county", "name": rec["NAMELSAD"], "state": rec["STUSPS"]},
                            geom.simplify(COUNTY_TOLERANCE, preserve_topology=True)))
        kept += 1
    log.info("kept %d counties near the districts", kept)
    write_geojson(out_dir / "basemap.geo.json", base)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
