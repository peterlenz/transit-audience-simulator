"""
exposure_model.py
=================
Computes an H3 hexagonal exposure zone around a transit route, simulating
a simplified physics-based viewshed — the geographic area from which a
person could plausibly see an advertisement placed on the transit vehicle
or at stops along the route.

How it works (in plain English):
    1. We take the route's path (a line on a map).
    2. We "inflate" that line outward by a configurable distance (the
       viewshed radius) to create a polygon representing the area within
       visual range of the route.
    3. We tile that polygon with H3 hexagons — a global hexagonal grid
       system used in spatial analytics.  Each hex is roughly street-block
       sized (resolution 9 ≈ 174 m edge length).
    4. We return one row per hex cell with its geographic centre and area,
       ready for downstream population/demographic overlays.

The `time_of_day` parameter is stored as metadata on the output so the
audience model can apply different population-weighting curves depending
on when the ad exposure occurs (e.g. morning commuters vs. evening
leisure traffic).

Usage (CLI):
    python src/exposure_model.py

    Runs the model on the first route in the DuckDB database and prints
    a summary of the computed exposure zone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import duckdb
import h3
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon, shape
from shapely.ops import transform
from shapely import wkt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Path to the local DuckDB file written by gtfs_parser.py.
DB_PATH = Path(__file__).parent.parent / "data" / "routes.duckdb"

# H3 resolution 9 gives hexagons with ~174 m edge length — a good match
# for street-level audience measurement where a pedestrian can see an ad
# from about one block away.
H3_RESOLUTION = 9

# Allowed values for time_of_day — affects downstream population weighting.
TimeOfDay = Literal["morning_peak", "midday", "afternoon_peak", "evening"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ExposureZone:
    """The result of running the exposure model on a single route.

    Attributes:
        route_id:           Identifier of the transit route.
        viewshed_distance_m: Buffer radius used (metres).
        time_of_day:        Period label for population weighting downstream.
        h3_resolution:      H3 grid resolution used.
        hexagons:           DataFrame with one row per hex in the zone.
                            Columns: h3_index, hex_center_lat, hex_center_lng,
                            area_sqkm.
    """

    route_id: str
    viewshed_distance_m: float
    time_of_day: TimeOfDay
    h3_resolution: int
    hexagons: pd.DataFrame = field(repr=False)


@dataclass
class ExposureStats:
    """Summary statistics for an exposure zone.

    Attributes:
        route_id:             The transit route identifier.
        total_hexes:          Number of H3 cells in the exposure zone.
        total_area_sqkm:      Total area of all hex cells combined (km²).
        route_length_km:      Length of the original route (km).
        viewshed_distance_m:  Buffer radius used (metres).
        time_of_day:          Period label for weighting.
    """

    route_id: str
    total_hexes: int
    total_area_sqkm: float
    route_length_km: float
    viewshed_distance_m: float
    time_of_day: TimeOfDay


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def buffer_route(
    geometry_wkt: str,
    viewshed_distance_m: float = 100.0,
) -> Polygon:
    """Expand a route linestring into a viewshed polygon.

    We buffer by a given number of metres.  Because the route coordinates
    are in WGS-84 (degrees), we first project to a metre-based coordinate
    system (Web Mercator EPSG:3857), apply the buffer, then project back to
    WGS-84.  This gives an accurate metric buffer regardless of latitude.

    Args:
        geometry_wkt:       The route path as a WKT LineString string.
        viewshed_distance_m: How far from the route an ad is visible (metres).

    Returns:
        A Shapely Polygon in WGS-84 coordinates representing the viewshed
        area around the route.
    """
    # Parse the WKT string into a Shapely geometry.
    route_geom = wkt.loads(geometry_wkt)

    # Transformers: WGS-84 (lon/lat) ↔ Web Mercator (metres).
    to_metres = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    to_wgs84 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

    # Project to metres, buffer, project back.
    route_metres = transform(to_metres.transform, route_geom)
    buffered_metres = route_metres.buffer(viewshed_distance_m)
    buffered_wgs84 = transform(to_wgs84.transform, buffered_metres)

    return buffered_wgs84


def polygon_to_h3_hexagons(
    polygon: Polygon,
    resolution: int = H3_RESOLUTION,
) -> list[str]:
    """Convert a polygon into a set of H3 hexagonal cell indices.

    H3 is Uber's open-source hierarchical hexagonal grid.  We use it
    because hexagons tile the plane with uniform adjacency (every cell
    has exactly 6 neighbours) and roughly equal area — ideal for spatial
    aggregation and joining with Census data.

    We use the 'overlap' containment mode so that any hex cell whose area
    intersects the viewshed polygon is included.  The default 'center'
    mode would only keep hexes whose centre falls inside the polygon,
    which misses many cells along a narrow corridor like a buffered route.

    Args:
        polygon: A Shapely Polygon in WGS-84 coordinates.
        resolution: H3 resolution level (0–15).  9 is street-level.

    Returns:
        A sorted list of H3 cell index strings covering the polygon.
    """
    # Convert the Shapely polygon to an H3Shape via its GeoJSON interface.
    h3shape = h3.geo_to_h3shape(polygon.__geo_interface__)

    # Use 'overlap' mode: include every hex that touches the polygon,
    # not just those whose centre falls strictly inside it.
    hex_set = h3.h3shape_to_cells_experimental(
        h3shape, res=resolution, contain="overlap"
    )

    return sorted(hex_set)


def build_hex_dataframe(hex_indices: list[str]) -> pd.DataFrame:
    """Build a DataFrame with hex metadata for each H3 cell.

    For each hexagon we compute:
    • Its geographic centre (latitude, longitude) — useful for map display
      and for joining with point-based datasets.
    • Its area in square kilometres — used to apportion population density.

    Args:
        hex_indices: List of H3 cell index strings.

    Returns:
        DataFrame with columns: h3_index, hex_center_lat, hex_center_lng,
        area_sqkm.
    """
    records = []

    for h in hex_indices:
        # h3.cell_to_latlng returns (lat, lng) tuple.
        lat, lng = h3.cell_to_latlng(h)

        # h3.cell_area returns area; units can be 'km^2' or 'm^2'.
        area_km2 = h3.cell_area(h, unit="km^2")

        records.append({
            "h3_index": h,
            "hex_center_lat": lat,
            "hex_center_lng": lng,
            "area_sqkm": area_km2,
        })

    return pd.DataFrame(records)


def compute_exposure_zone(
    route_id: str,
    geometry_wkt: str,
    viewshed_distance_m: float = 100.0,
    time_of_day: TimeOfDay = "morning_peak",
) -> ExposureZone:
    """Run the full exposure model pipeline for a single route.

    This is the main entry point.  It chains together:
      buffer_route → polygon_to_h3_hexagons → build_hex_dataframe

    and packages the result into an ExposureZone object that carries both
    the hex-level data and the configuration metadata needed by downstream
    models.

    Args:
        route_id:           Identifier for the transit route.
        geometry_wkt:       Route geometry as WKT (from DuckDB).
        viewshed_distance_m: Visibility radius in metres (default 100 m).
        time_of_day:        One of morning_peak, midday, afternoon_peak,
                            evening.  Stored as metadata for the audience
                            model to use when weighting population exposure.

    Returns:
        An ExposureZone containing the hex DataFrame and all configuration
        metadata.
    """
    # Step 1: Buffer the route into a viewshed polygon.
    viewshed_polygon = buffer_route(geometry_wkt, viewshed_distance_m)

    # Step 2: Tile the polygon with H3 hexagons.
    hex_indices = polygon_to_h3_hexagons(viewshed_polygon, resolution=H3_RESOLUTION)

    # Step 3: Build the output DataFrame with hex centres and areas.
    hex_df = build_hex_dataframe(hex_indices)

    return ExposureZone(
        route_id=route_id,
        viewshed_distance_m=viewshed_distance_m,
        time_of_day=time_of_day,
        h3_resolution=H3_RESOLUTION,
        hexagons=hex_df,
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_exposure_stats(
    zone: ExposureZone,
    route_length_km: float,
) -> ExposureStats:
    """Compute summary statistics for an exposure zone.

    These statistics give a non-technical stakeholder a quick sense of:
    • How many city-block-sized areas the ad could be seen from.
    • The total ground area covered by the viewshed.
    • How that compares to the route's total length.

    Args:
        zone:            An ExposureZone produced by compute_exposure_zone().
        route_length_km: The route's total geodesic length (from DuckDB).

    Returns:
        An ExposureStats summary object.
    """
    total_hexes = len(zone.hexagons)
    total_area = zone.hexagons["area_sqkm"].sum()

    return ExposureStats(
        route_id=zone.route_id,
        total_hexes=total_hexes,
        total_area_sqkm=round(total_area, 4),
        route_length_km=route_length_km,
        viewshed_distance_m=zone.viewshed_distance_m,
        time_of_day=zone.time_of_day,
    )


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

def test_exposure_model() -> None:
    """Run the exposure model on all routes from DuckDB and print stats.

    This function serves as a quick integration test: it reads real routes
    from the database, runs the full pipeline, and prints a human-readable
    summary so you can confirm the numbers look reasonable.
    """
    print("\n=== Exposure Model — Integration Test ===\n")

    # Read all routes from DuckDB.
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        rows = con.execute("""
            SELECT route_id, route_name, geometry_wkt, total_distance_km
            FROM routes
            ORDER BY route_id
        """).fetchall()
    finally:
        con.close()

    if not rows:
        print("[error] No routes found in DuckDB. Run gtfs_parser.py first.")
        return

    # Test each route with the default viewshed and two time-of-day values.
    for route_id, route_name, geometry_wkt, route_length_km in rows:
        print(f"Route: {route_name} (ID: {route_id})")
        print(f"  Route length: {route_length_km:.2f} km")

        for distance in [100.0, 200.0]:
            zone = compute_exposure_zone(
                route_id=route_id,
                geometry_wkt=geometry_wkt,
                viewshed_distance_m=distance,
                time_of_day="morning_peak",
            )

            stats = compute_exposure_stats(zone, route_length_km)

            print(f"  [{distance:.0f} m buffer]  "
                  f"hexes={stats.total_hexes:,}  "
                  f"area={stats.total_area_sqkm:.3f} km²")

        print()

    # Show a sample hex DataFrame from the last route.
    print("Sample hexagons from last route (first 5 rows):")
    print(zone.hexagons.head().to_string(index=False))
    print()


if __name__ == "__main__":
    test_exposure_model()
