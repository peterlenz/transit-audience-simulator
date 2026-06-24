"""
gtfs_parser.py
==============
Ingests a GTFS zip archive and extracts clean transit route geometries for
use in the audience measurement pipeline.

GTFS (General Transit Feed Specification) is the open data standard that
transit agencies use to publish their schedules and geographic routes.
This module reads the raw feed, reconstructs the physical path each route
travels as a geographic line (a "LineString"), and stores the results in a
local DuckDB database so every downstream module can query them with SQL.

Usage (CLI):
    python src/gtfs_parser.py

    Prints a summary table of all parsed routes and confirms the database
    was written successfully.
"""

import io
import os
import sys
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import requests
from pyproj import Geod
from shapely.geometry import LineString
from tabulate import tabulate

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# San Diego MTS publishes its GTFS feed at this URL.  The file is a ZIP
# containing several plain-text CSV files that describe routes, schedules,
# and geographic shapes.
GTFS_URL = "https://www.sdmts.com/sites/default/files/attachments/google_transit.zip"

# All raw downloaded files are stored under /data/ so they can be reused
# without re-downloading on subsequent runs.
DATA_DIR = Path(__file__).parent.parent / "data"

GTFS_ZIP_PATH = DATA_DIR / "google_transit.zip"

# The DuckDB database file that stores parsed route geometries.
DB_PATH = DATA_DIR / "routes.duckdb"

# We only sample a handful of routes to keep the demo fast.  Increase this
# number (or set to None) to parse the full feed.
MAX_ROUTES = 3

# Minimum number of shape points a route must have to be considered valid.
# Routes with fewer points produce degenerate geometries and are skipped.
MIN_SHAPE_POINTS = 2


# ---------------------------------------------------------------------------
# Step 1 – Download the GTFS feed
# ---------------------------------------------------------------------------

def download_gtfs(url: str, dest: Path) -> Path:
    """Download the GTFS zip archive from the transit agency's website.

    The file is only downloaded when it is not already present on disk,
    so repeated runs don't waste bandwidth.

    Args:
        url:  Public URL to the GTFS zip file.
        dest: Local file path where the zip should be saved.

    Returns:
        The path to the downloaded (or already-existing) zip file.
    """
    if dest.exists():
        print(f"[cache] GTFS zip already present at {dest} — skipping download.")
        return dest

    print(f"[download] Fetching GTFS feed from {url} …")
    dest.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, timeout=60, stream=True)
    response.raise_for_status()

    total_bytes = 0
    with open(dest, "wb") as fh:
        for chunk in response.iter_content(chunk_size=1024 * 64):
            fh.write(chunk)
            total_bytes += len(chunk)

    size_mb = total_bytes / 1_048_576
    print(f"[download] Saved {size_mb:.1f} MB → {dest}")
    return dest


# ---------------------------------------------------------------------------
# Step 2 – Read the GTFS tables we need
# ---------------------------------------------------------------------------

def read_gtfs_tables(zip_path: Path) -> dict[str, pd.DataFrame]:
    """Read the relevant GTFS text files from a zip archive into DataFrames.

    A GTFS archive is just a zip of CSV files.  We only need three of them:

    • shapes.txt      – ordered latitude/longitude waypoints that describe
                         the physical path a vehicle travels.
    • trips.txt       – links each trip to both a route_id and a shape_id,
                         giving us the bridge between geographic shapes and
                         named routes.
    • stop_times.txt  – every scheduled stop for every trip; we use it to
                         count how many stops each route serves.
    • routes.txt      – human-readable route names and identifiers.

    Args:
        zip_path: Path to the downloaded GTFS zip file.

    Returns:
        A dictionary mapping table name → DataFrame, e.g.
        {"shapes": pd.DataFrame, "trips": pd.DataFrame, ...}
    """
    needed = {
        "shapes":     "shapes.txt",
        "trips":      "trips.txt",
        "stop_times": "stop_times.txt",
        "routes":     "routes.txt",
    }

    tables: dict[str, pd.DataFrame] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        available = zf.namelist()
        for key, filename in needed.items():
            # Some feeds nest files inside a subdirectory — handle that.
            matches = [n for n in available if n.endswith(filename)]
            if not matches:
                raise FileNotFoundError(
                    f"{filename} not found inside {zip_path}.  "
                    f"Available files: {available}"
                )
            with zf.open(matches[0]) as fh:
                df = pd.read_csv(fh, dtype=str)
                # Strip any stray whitespace from column names and values.
                df.columns = df.columns.str.strip()
                df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
                tables[key] = df
                print(f"[read] {filename}: {len(df):,} rows, columns={list(df.columns)}")

    return tables


# ---------------------------------------------------------------------------
# Step 3 – Build route → shape mapping
# ---------------------------------------------------------------------------

def build_route_shape_map(
    trips: pd.DataFrame,
    routes: pd.DataFrame,
    max_routes: int | None = MAX_ROUTES,
) -> pd.DataFrame:
    """Map each route to one representative shape_id and its human-readable name.

    A single route can have many trips, and each trip can reference a
    different shape (e.g. inbound vs. outbound, peak vs. off-peak variants).
    For our purposes we pick the most-common shape for each route as the
    canonical geometry — that shape represents the longest / most typical
    path the vehicle takes.

    Args:
        trips:      The trips.txt DataFrame from the GTFS feed.
        routes:     The routes.txt DataFrame for human-readable names.
        max_routes: Limit the output to this many routes (for demo speed).
                    Pass None to parse every route in the feed.

    Returns:
        A DataFrame with columns [route_id, route_name, shape_id], one row
        per route, using the most-frequent shape for that route.
    """
    # Count how many trips use each (route_id, shape_id) combination.
    trip_counts = (
        trips.groupby(["route_id", "shape_id"])
        .size()
        .reset_index(name="trip_count")
    )

    # Keep only the shape_id that appears most often for each route.
    most_common = (
        trip_counts
        .sort_values("trip_count", ascending=False)
        .drop_duplicates(subset=["route_id"])
        .reset_index(drop=True)
    )

    # Attach human-readable names from routes.txt.
    # We prefer the short name (e.g. "7", "215") but fall back to long name.
    routes_slim = routes[["route_id", "route_short_name", "route_long_name"]].copy()
    routes_slim["route_name"] = routes_slim["route_short_name"].where(
        routes_slim["route_short_name"].notna() & (routes_slim["route_short_name"] != ""),
        other=routes_slim["route_long_name"],
    )

    merged = most_common.merge(
        routes_slim[["route_id", "route_name"]], on="route_id", how="left"
    )

    # Apply optional cap so the demo doesn't run for minutes.
    if max_routes is not None:
        merged = merged.head(max_routes)

    print(f"[map] Selected {len(merged)} route(s) for parsing.")
    return merged[["route_id", "route_name", "shape_id"]]


# ---------------------------------------------------------------------------
# Step 4 – Build LineString geometries from shape points
# ---------------------------------------------------------------------------

def build_route_geometries(
    route_shape_map: pd.DataFrame,
    shapes: pd.DataFrame,
) -> pd.DataFrame:
    """Convert GTFS shape waypoints into Shapely LineString geometries.

    shapes.txt contains one row per waypoint per shape, ordered by
    shape_pt_sequence.  We group the rows by shape_id, sort them, and
    connect them into a single continuous line — the same path the vehicle
    drives along the street network.

    Args:
        route_shape_map: Output of build_route_shape_map(); tells us which
                         shape_id belongs to each route.
        shapes:          The shapes.txt DataFrame (shape_id, lat, lon, seq).

    Returns:
        A DataFrame with columns:
        [route_id, route_name, shape_id, geometry, point_count]
        where geometry is a Shapely LineString in WGS-84 (EPSG:4326).
    """
    # Cast coordinate columns to float so we can do math on them.
    shapes = shapes.copy()
    shapes["shape_pt_lat"] = shapes["shape_pt_lat"].astype(float)
    shapes["shape_pt_lon"] = shapes["shape_pt_lon"].astype(float)
    shapes["shape_pt_sequence"] = shapes["shape_pt_sequence"].astype(int)

    records = []

    for _, row in route_shape_map.iterrows():
        shape_id = row["shape_id"]

        # Filter to just this shape's waypoints and sort them in order.
        pts = (
            shapes[shapes["shape_id"] == shape_id]
            .sort_values("shape_pt_sequence")[["shape_pt_lon", "shape_pt_lat"]]
            .values
            .tolist()
        )

        if len(pts) < MIN_SHAPE_POINTS:
            print(
                f"[skip] route={row['route_id']} has only {len(pts)} point(s) "
                f"for shape={shape_id} — skipping."
            )
            continue

        # Shapely LineString expects (lon, lat) — i.e. (x, y) — which is the
        # standard geographic convention even though humans say "lat, lon".
        geometry = LineString(pts)

        records.append({
            "route_id":    row["route_id"],
            "route_name":  row["route_name"],
            "shape_id":    shape_id,
            "geometry":    geometry,
            "point_count": len(pts),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Step 5 – Count stops per route
# ---------------------------------------------------------------------------

def count_stops_per_route(
    route_shape_map: pd.DataFrame,
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
) -> pd.Series:
    """Count the number of unique stops each route serves.

    A "stop" is a physical boarding/alighting location.  Multiple trips on
    the same route may visit different stops (e.g. express vs. local), so
    we count the union of all stops across every trip on the route.

    Args:
        route_shape_map: The route→shape mapping from build_route_shape_map().
        trips:           trips.txt DataFrame.
        stop_times:      stop_times.txt DataFrame.

    Returns:
        A pandas Series indexed by route_id with unique stop counts as values.
    """
    # Map trip_id → route_id so we can aggregate by route.
    trip_to_route = trips[["trip_id", "route_id"]].copy()

    # Join stop_times to get route_id on each stop-time row.
    st_with_route = stop_times[["trip_id", "stop_id"]].merge(
        trip_to_route, on="trip_id", how="left"
    )

    # Only count stops for the routes we're actually parsing.
    st_with_route = st_with_route[
        st_with_route["route_id"].isin(route_shape_map["route_id"])
    ]

    # Count distinct stops per route.
    stop_counts = (
        st_with_route
        .groupby("route_id")["stop_id"]
        .nunique()
        .rename("stop_count")
    )

    return stop_counts


# ---------------------------------------------------------------------------
# Step 6 – Compute geodesic route length
# ---------------------------------------------------------------------------

def compute_route_length_km(geometry: LineString) -> float:
    """Compute the true geodesic length of a route LineString in kilometres.

    A "geodesic" distance follows the curve of the Earth's surface, which
    gives a more accurate answer than flat Euclidean math — especially for
    long routes or routes far from the equator.

    We use the WGS-84 ellipsoid (the standard GPS coordinate system) via
    the pyproj library.

    Args:
        geometry: A Shapely LineString in WGS-84 longitude/latitude.

    Returns:
        Total route length in kilometres, rounded to three decimal places.
    """
    geod = Geod(ellps="WGS84")

    coords = list(geometry.coords)   # list of (lon, lat) tuples
    if len(coords) < 2:
        return 0.0

    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]

    # inv_intermediate returns the geodesic distances between consecutive
    # pairs of points along the line.
    _, _, distances_m = geod.inv(lons[:-1], lats[:-1], lons[1:], lats[1:])

    total_km = sum(distances_m) / 1_000.0
    return round(total_km, 3)


# ---------------------------------------------------------------------------
# Step 7 – Assemble final records and write to DuckDB
# ---------------------------------------------------------------------------

def assemble_route_records(
    geometries: pd.DataFrame,
    stop_counts: pd.Series,
) -> pd.DataFrame:
    """Combine geometry, stop counts, and distance into the final route table.

    This is the canonical record for a route in our system.  Every column
    here maps to a column in the DuckDB `routes` table.

    Args:
        geometries:  Output of build_route_geometries() — one row per route.
        stop_counts: Output of count_stops_per_route() — stop count per route.

    Returns:
        A clean DataFrame ready to be written to DuckDB with columns:
        [route_id, route_name, geometry_wkt, stop_count, total_distance_km]
    """
    records = []

    for _, row in geometries.iterrows():
        route_id = row["route_id"]

        # WKT (Well-Known Text) is a standard plain-text format for geometry,
        # e.g. "LINESTRING (-117.1 32.7, -117.2 32.8, ...)".  DuckDB can
        # store and query it with its spatial extension.
        geometry_wkt = row["geometry"].wkt

        stop_count = int(stop_counts.get(route_id, 0))
        total_distance_km = compute_route_length_km(row["geometry"])

        records.append({
            "route_id":           route_id,
            "route_name":         row["route_name"],
            "geometry_wkt":       geometry_wkt,
            "stop_count":         stop_count,
            "total_distance_km":  total_distance_km,
        })

    return pd.DataFrame(records)


def write_to_duckdb(df: pd.DataFrame, db_path: Path) -> None:
    """Persist the route table to a local DuckDB file.

    DuckDB is a fast, embedded analytical database — no server required.
    The file it creates can be read by any other module in this project with
    a simple `duckdb.connect(db_path)` call.

    If the `routes` table already exists it is replaced entirely so that
    re-running the parser always produces a fresh, consistent state.

    Args:
        df:      The assembled route DataFrame from assemble_route_records().
        db_path: File path for the DuckDB database (created if absent).
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path))
    try:
        con.execute("DROP TABLE IF EXISTS routes")
        con.execute("""
            CREATE TABLE routes (
                route_id          VARCHAR,
                route_name        VARCHAR,
                geometry_wkt      TEXT,
                stop_count        INTEGER,
                total_distance_km DOUBLE
            )
        """)
        # Register the in-memory DataFrame so DuckDB can INSERT from it.
        con.register("routes_df", df)
        con.execute("INSERT INTO routes SELECT * FROM routes_df")
        row_count = con.execute("SELECT COUNT(*) FROM routes").fetchone()[0]
        print(f"[db] Wrote {row_count} route(s) to {db_path}")
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Step 8 – CLI summary
# ---------------------------------------------------------------------------

def print_summary(db_path: Path) -> None:
    """Query DuckDB and print a formatted summary table of all parsed routes.

    This gives a non-technical reviewer a quick sanity check:  route names,
    stop counts, and distances should look plausible for the city's network.

    Args:
        db_path: Path to the DuckDB file written by write_to_duckdb().
    """
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = con.execute("""
            SELECT
                route_id,
                route_name,
                stop_count,
                total_distance_km,
                LENGTH(geometry_wkt) AS wkt_chars
            FROM routes
            ORDER BY route_id
        """).fetchall()
    finally:
        con.close()

    headers = [
        "Route ID",
        "Route Name",
        "Stops",
        "Distance (km)",
        "WKT Length (chars)",
    ]

    print("\n" + "=" * 60)
    print("  Parsed Transit Routes — San Diego MTS GTFS")
    print("=" * 60)
    print(tabulate(rows, headers=headers, tablefmt="rounded_outline", floatfmt=".3f"))
    print(f"\nDatabase: {db_path}\n")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full GTFS ingestion pipeline end-to-end.

    Execution order:
    1. Download the GTFS zip (or use the cached copy).
    2. Read shapes, trips, stop_times, and routes tables.
    3. Map routes to their most-common shape_id.
    4. Build LineString geometries from shape waypoints.
    5. Count stops per route across all trips.
    6. Compute geodesic route lengths.
    7. Assemble the final record set and write to DuckDB.
    8. Print a CLI summary table for manual review.
    """
    print("\n=== Transit Route Audience Measurement Simulator ===")
    print("=== GTFS Ingestion Pipeline                       ===\n")

    # 1. Download
    zip_path = download_gtfs(GTFS_URL, GTFS_ZIP_PATH)

    # 2. Read raw tables
    tables = read_gtfs_tables(zip_path)
    shapes     = tables["shapes"]
    trips      = tables["trips"]
    stop_times = tables["stop_times"]
    routes_df  = tables["routes"]

    # 3. Map routes → representative shape
    route_shape_map = build_route_shape_map(trips, routes_df, max_routes=MAX_ROUTES)

    # 4. Build geometries
    geometries = build_route_geometries(route_shape_map, shapes)
    if geometries.empty:
        print("[error] No valid geometries produced. Check the GTFS feed.")
        sys.exit(1)

    # 5. Count stops
    stop_counts = count_stops_per_route(route_shape_map, trips, stop_times)

    # 6 + 7. Assemble records (distance is computed inside) and write to DB
    route_records = assemble_route_records(geometries, stop_counts)
    write_to_duckdb(route_records, DB_PATH)

    # 8. Print summary
    print_summary(DB_PATH)


if __name__ == "__main__":
    main()
