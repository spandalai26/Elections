"""Interactive old-vs-new map: each plan is a toggleable layer colored by 2026 margin."""
from __future__ import annotations

import branca.colormap as cm
import folium
import geopandas as gpd
import pandas as pd


def _layer(shapes: gpd.GeoDataFrame, results: pd.DataFrame, name: str, cmap, show: bool) -> folium.GeoJson:
    g = shapes.merge(results[["D", "R", "margin_pts", "winner"]], left_on="district", right_index=True, how="left")
    g = g.to_crs("EPSG:4326")
    g["label"] = g.apply(
        lambda r: (
            f"{name} FL-{int(r.district)}: N/A"
            if pd.isna(r.margin_pts)
            else f"{name} FL-{int(r.district)}: {'D' if r.margin_pts > 0 else 'R'}+{abs(r.margin_pts):.1f}"
        ),
        axis=1,
    )
    g["margin_pts"] = g["margin_pts"].where(pd.notna(g["margin_pts"]), None)

    def _style(f):
        m = f["properties"].get("margin_pts")
        fill = "#cccccc" if (m is None or pd.isna(m)) else cmap(max(-40.0, min(40.0, float(m))))
        return {"fillColor": fill, "color": "#333", "weight": 1, "fillOpacity": 0.7}

    return folium.GeoJson(
        g[["district", "label", "margin_pts", "geometry"]],
        name=name,
        show=show,
        style_function=_style,
        tooltip=folium.GeoJsonTooltip(fields=["label"], labels=False),
    )


def build_map(layers: dict[str, tuple[gpd.GeoDataFrame, pd.DataFrame]], out_path: str) -> None:
    """layers: {"2022 map (House votes)": (shapes, district_table), ...}. First layer shown by default."""
    cmap = cm.LinearColormap(["#b2182b", "#f7f7f7", "#2166ac"], vmin=-40, vmax=40,
                             caption="2026 two-party margin (R ← → D, points)")
    m = folium.Map(location=[27.8, -83.5], zoom_start=6, tiles="OpenStreetMap")
    for i, (name, (shapes, table)) in enumerate(layers.items()):
        _layer(shapes, table, name, cmap, show=(i == 0)).add_to(m)
    cmap.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(out_path)
