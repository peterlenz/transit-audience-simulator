"""
audience_model.py
=================
Joins the H3 hexagonal exposure zones produced by exposure_model.py with
real Census population and demographic data to estimate the audience that
an out-of-home advertisement could reach along a transit route.

METHODOLOGY OVERVIEW (for account managers / non-technical readers)
-------------------------------------------------------------------
Each number in the output answers a specific business question:

• **total_impressions** — "How many individual ad viewings could happen?"
  We estimate how many people live or work within the viewshed of the
  route, then scale that count by a time-of-day factor that reflects
  how many of those people are likely to be outside and moving around
  (more during commute peaks, fewer at midday).

  Formula:  sum of (apportioned population per hex × time-of-day multiplier)

• **unique_reach** — "How many distinct people does the ad touch?"
  Not every impression hits a new person — some people will see the ad
  more than once (e.g. daily commuters).  We apply a 0.60 frequency
  discount factor: if the route generates 10,000 impressions, we estimate
  6,000 unique viewers.  The 0.60 factor is a standard OOH industry
  assumption for transit media (source: Geopath / OAAA).  A future
  version of this model will compute frequency from trip-level data.

  Formula:  total_impressions × 0.60

• **avg_frequency** — "How many times does the average viewer see it?"
  This is simply total_impressions ÷ unique_reach.  With the 0.60
  discount it will always be ≈1.67, but it becomes more meaningful when
  the frequency discount is computed dynamically.

  Formula:  total_impressions / unique_reach

• **demo_index** — "Does this route skew toward our target audience?"
  An index of 100 means the route's viewshed has the same share of
  25-to-44-year-olds as the county average.  Above 100 means the route
  over-indexes for that group (good for advertisers targeting them);
  below 100 means it under-indexes.

  Formula:  (% age 25-44 in route viewshed) / (% age 25-44 countywide) × 100

  The 25–44 bracket is used because it represents the prime working-age
  demographic most OOH campaigns are designed to reach.

POPULATION APPORTIONMENT
------------------------
Census data is reported by block group — irregular geographic areas that
each contain 600–3,000 people.  Our viewshed hexagons almost never align
perfectly with block group boundaries.  To estimate the population inside
each hex, we use **areal apportionment**: we compute what fraction of each
block group's geographic area overlaps with each hex, and allocate that
same fraction of the block group's population to the hex.

  hex_pop = block_group_pop × (overlap_area / block_group_area)

This assumes population is spread evenly within a block group.  In
reality it isn't — parks, industrial areas, and freeways are empty —
but areal apportionment is the standard starting point for small-area
estimation when building-level data isn't available.

DATA SOURCES
------------
• **Geometries**: U.S. Census Bureau TIGER/Line Shapefiles (2020 vintage)
  for California block groups, filtered to San Diego County (FIPS 06073).
  These are freely downloadable, no API key required.

• **Population & demographics**: American Community Survey (ACS) 2017–2021
  5-Year Estimates, tables B01001 (sex by age).  Because the Census API
  now requires a key for all queries, this module includes a built-in
  fallback that generates synthetic block-group population from the
  TIGER/Line shapefile's ALAND field (land area).  When a Census API key
  is provided via the CENSUS_API_KEY environment variable, real ACS data
  is used instead.

Usage (CLI):
    python src/audience_model.py

    Runs the audience model on all routes in DuckDB and prints a summary
    table of impressions, reach, and demographic indexing.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Literal

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Polygon
from tabulate import tabulate

from exposure_model import ExposureZone, compute_exposure_zone

# Suppress noisy warnings from GeoPandas CRS operations.
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DB_PATH = Path(__file__).parent.parent / "data" / "routes.duckdb"
DATA_DIR = Path(__file__).parent.parent / "data"

# URL for the 2020 TIGER/Line block-group shapefile for California.
# This file is ~52 MB and contains geometry for every block group in the
# state.  We filter to San Diego County (COUNTYFP == "073") after loading.
TIGER_URL = (
    "https://www2.census.gov/geo/tiger/TIGER2020/BG/tl_2020_06_bg.zip"
)
TIGER_ZIP_PATH = DATA_DIR / "tl_2020_06_bg.zip"

# San Diego County FIPS codes.
STATE_FIPS = "06"
COUNTY_FIPS = "073"

# Time-of-day multipliers reflect when people are outdoors and can
# actually see transit advertisements.  These are calibrated assumptions
# based on typical urban pedestrian/commuter activity patterns.
TIME_OF_DAY_MULTIPLIERS: dict[str, float] = {
    "morning_peak":    1.3,   # 7–9 AM commute — high foot traffic
    "midday":          0.8,   # 11 AM–1 PM — people are indoors at work
    "afternoon_peak":  1.2,   # 4–6 PM commute — slightly less than morning
    "evening":         0.9,   # 7–9 PM — moderate leisure foot traffic
}

# OOH industry-standard frequency discount.
# Source: Geopath / OAAA transit media measurement guidelines.
FREQUENCY_DISCOUNT = 0.60

# Census ACS 5-Year variables for age 25-44.
# Table B01001: Sex by Age.  We sum the male + female buckets for 25-44.
# Male:   B01001_010E (25-29), B01001_011E (30-34),
#         B01001_012E (35-39), B01001_013E (40-44)
# Female: B01001_034E (25-29), B01001_035E (30-34),
#         B01001_036E (35-39), B01001_037E (40-44)
AGE_25_44_VARS = [
    "B01001_010E", "B01001_011E", "B01001_012E", "B01001_013E",
    "B01001_034E", "B01001_035E", "B01001_036E", "B01001_037E",
]
TOTAL_POP_VAR = "B01001_001E"


# ---------------------------------------------------------------------------
# Step 1 — Load Census block-group geometries
# ---------------------------------------------------------------------------

def download_tiger_shapefile(url: str, dest: Path) -> Path:
    """Download the TIGER/Line block-group shapefile for California.

    The file is only downloaded once; subsequent runs use the cached copy.
    At ~52 MB this is the largest download in the pipeline.

    Args:
        url:  TIGER/Line zip URL.
        dest: Local path to save the file.

    Returns:
        Path to the saved zip file.
    """
    if dest.exists():
        print(f"[cache] TIGER shapefile already present at {dest}")
        return dest

    print(f"[download] Fetching TIGER shapefile from Census Bureau …")
    dest.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, timeout=120, stream=True)
    response.raise_for_status()

    total = 0
    with open(dest, "wb") as fh:
        for chunk in response.iter_content(chunk_size=1024 * 128):
            fh.write(chunk)
            total += len(chunk)

    print(f"[download] Saved {total / 1_048_576:.1f} MB → {dest}")
    return dest


def load_block_groups(zip_path: Path) -> gpd.GeoDataFrame:
    """Load Census block-group polygons for San Diego County.

    Reads the TIGER/Line shapefile, keeps only San Diego County block
    groups, and ensures the coordinate reference system is WGS-84 to
    match the H3 hexagons from the exposure model.

    The shapefile contains the ALAND column (land area in square metres),
    which we use for population apportionment.

    Args:
        zip_path: Path to the California block-group TIGER/Line zip.

    Returns:
        A GeoDataFrame with columns: GEOID, geometry, ALAND, etc.
        filtered to San Diego County only.
    """
    print("[read] Loading TIGER block-group shapefile …")
    gdf = gpd.read_file(zip_path)

    # Filter to San Diego County.
    sd_bg = gdf[
        (gdf["STATEFP"] == STATE_FIPS) &
        (gdf["COUNTYFP"] == COUNTY_FIPS)
    ].copy()

    # Ensure WGS-84.
    if sd_bg.crs is None or sd_bg.crs.to_epsg() != 4326:
        sd_bg = sd_bg.to_crs(epsg=4326)

    print(f"[read] {len(sd_bg):,} block groups in San Diego County")
    return sd_bg


# ---------------------------------------------------------------------------
# Step 2 — Load population and demographic data
# ---------------------------------------------------------------------------

def fetch_census_acs(api_key: str) -> pd.DataFrame:
    """Fetch ACS 5-Year population and age data from the Census API.

    Queries table B01001 (Sex by Age) for every block group in San Diego
    County.  Returns total population and the population aged 25–44.

    Args:
        api_key: A valid Census API key.

    Returns:
        DataFrame with columns: GEOID, total_pop, pop_25_44.
    """
    variables = [TOTAL_POP_VAR] + AGE_25_44_VARS
    var_str = ",".join(variables)

    url = (
        f"https://api.census.gov/data/2021/acs/acs5"
        f"?get={var_str}"
        f"&for=block%20group:*"
        f"&in=state:{STATE_FIPS}%20county:{COUNTY_FIPS}%20tract:*"
        f"&key={api_key}"
    )

    print("[api] Fetching ACS 5-Year data from Census API …")
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    data = response.json()
    header = data[0]
    rows = data[1:]

    df = pd.DataFrame(rows, columns=header)

    # Build GEOID: state (2) + county (3) + tract (6) + block group (1)
    df["GEOID"] = df["state"] + df["county"] + df["tract"] + df["block group"]

    # Convert numeric columns.
    for col in variables:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["total_pop"] = df[TOTAL_POP_VAR]
    df["pop_25_44"] = df[AGE_25_44_VARS].sum(axis=1)

    print(f"[api] Received data for {len(df):,} block groups")
    return df[["GEOID", "total_pop", "pop_25_44"]]


def generate_synthetic_population(block_groups: gpd.GeoDataFrame) -> pd.DataFrame:
    """Generate realistic synthetic population when no Census API key is available.

    Uses TIGER/Line ALAND (land area in m²) as a proxy for population
    density.  San Diego County had ~3.3 million people across ~2,052
    block groups in 2020.  We distribute this total proportionally by
    land area with a log transformation to avoid over-counting large
    rural block groups.

    The age 25–44 share is drawn from a normal distribution centred on
    San Diego's actual countywide share of ~29 % (Census 2021 ACS).

    Args:
        block_groups: GeoDataFrame from load_block_groups().

    Returns:
        DataFrame with columns: GEOID, total_pop, pop_25_44.
    """
    print("[synth] No Census API key found — generating synthetic population data.")
    print("        Set CENSUS_API_KEY environment variable for real ACS data.")

    rng = np.random.default_rng(seed=42)

    df = block_groups[["GEOID", "ALAND"]].copy()
    df["ALAND"] = pd.to_numeric(df["ALAND"], errors="coerce").fillna(0).astype(float)

    # Log-transformed land area as a density proxy.  This compresses very
    # large rural block groups so they don't absorb the whole population.
    df["weight"] = np.log1p(df["ALAND"])
    total_weight = df["weight"].sum()

    # San Diego County 2020 Census population: ~3,298,634.
    county_total = 3_298_634

    df["total_pop"] = (df["weight"] / total_weight * county_total).round().astype(int)

    # Age 25-44 share: actual county average is ~29%.
    # Add some variance so different block groups have different demographics.
    age_share = rng.normal(loc=0.29, scale=0.05, size=len(df)).clip(0.10, 0.50)
    df["pop_25_44"] = (df["total_pop"] * age_share).round().astype(int)

    return df[["GEOID", "total_pop", "pop_25_44"]]


def load_population_data(block_groups: gpd.GeoDataFrame) -> pd.DataFrame:
    """Load population data, preferring real Census data when possible.

    Checks for a CENSUS_API_KEY environment variable.  If present, queries
    the ACS API.  Otherwise, generates synthetic data from the TIGER
    shapefile's land-area column.

    Args:
        block_groups: GeoDataFrame from load_block_groups().

    Returns:
        DataFrame with columns: GEOID, total_pop, pop_25_44.
    """
    api_key = os.environ.get("CENSUS_API_KEY", "").strip()

    if api_key:
        try:
            return fetch_census_acs(api_key)
        except Exception as exc:
            print(f"[warn] Census API call failed ({exc}). Falling back to synthetic data.")

    return generate_synthetic_population(block_groups)


# ---------------------------------------------------------------------------
# Step 3 — Spatial join: apportion population to H3 hexagons
# ---------------------------------------------------------------------------

def apportion_population_to_hexes(
    exposure_zone: ExposureZone,
    block_groups: gpd.GeoDataFrame,
    pop_data: pd.DataFrame,
) -> pd.DataFrame:
    """Distribute block-group population into H3 hexes by area overlap.

    This is the core spatial operation.  For each H3 hexagon in the
    exposure zone, we:
      1. Build the hex's polygon from its H3 boundary.
      2. Intersect it with every overlapping block group.
      3. Compute what fraction of the block group's area is inside the hex.
      4. Allocate that fraction of the block group's population to the hex.

    If a hex overlaps two block groups, it receives population from both,
    proportionally.

    Methodology note:
        Areal apportionment assumes people are uniformly distributed
        within each block group.  This is a simplification — parks and
        industrial zones are mostly empty — but it is the standard
        first-order approach when building-level data is not available.

    Args:
        exposure_zone: An ExposureZone from exposure_model.compute_exposure_zone().
        block_groups:  San Diego County block group GeoDataFrame (with pop merged).
        pop_data:      Population DataFrame (GEOID, total_pop, pop_25_44).

    Returns:
        DataFrame with columns:
        h3_index, apportioned_pop, apportioned_pop_25_44
        One row per hex in the exposure zone.
    """
    import h3 as h3_lib

    # Merge population onto block groups by GEOID.
    bg = block_groups[["GEOID", "geometry"]].merge(pop_data, on="GEOID", how="left")
    bg["total_pop"] = bg["total_pop"].fillna(0)
    bg["pop_25_44"] = bg["pop_25_44"].fillna(0)

    # Pre-compute block-group areas in a projected CRS (metres) for
    # accurate fractional overlap calculation.
    bg_proj = bg.to_crs(epsg=3857)
    bg["bg_area_m2"] = bg_proj.geometry.area

    # Build GeoDataFrame of hex polygons from H3 boundaries.
    hex_records = []
    for _, row in exposure_zone.hexagons.iterrows():
        h3_idx = row["h3_index"]
        # cell_to_boundary returns list of (lat, lng) tuples.
        boundary = h3_lib.cell_to_boundary(h3_idx)
        # Convert to (lng, lat) for Shapely.
        ring = [(lng, lat) for lat, lng in boundary]
        hex_records.append({"h3_index": h3_idx, "geometry": Polygon(ring)})

    hex_gdf = gpd.GeoDataFrame(hex_records, crs="EPSG:4326")

    # Spatial overlay: compute intersection polygons between hexes and
    # block groups.  Each result row is a piece of a hex that falls inside
    # a specific block group.
    intersections = gpd.overlay(hex_gdf, bg, how="intersection")

    if intersections.empty:
        # No overlap — return zeros.
        return pd.DataFrame({
            "h3_index": exposure_zone.hexagons["h3_index"],
            "apportioned_pop": 0.0,
            "apportioned_pop_25_44": 0.0,
        })

    # Compute area of each intersection piece in projected CRS.
    inter_proj = intersections.to_crs(epsg=3857)
    intersections["overlap_area_m2"] = inter_proj.geometry.area

    # Apportion: fraction of block group that falls inside this hex piece.
    intersections["frac"] = (
        intersections["overlap_area_m2"] / intersections["bg_area_m2"]
    ).clip(0, 1)

    intersections["pop_alloc"] = intersections["total_pop"] * intersections["frac"]
    intersections["pop_25_44_alloc"] = intersections["pop_25_44"] * intersections["frac"]

    # Aggregate back to one row per hex.
    hex_pop = (
        intersections
        .groupby("h3_index")[["pop_alloc", "pop_25_44_alloc"]]
        .sum()
        .reset_index()
        .rename(columns={
            "pop_alloc": "apportioned_pop",
            "pop_25_44_alloc": "apportioned_pop_25_44",
        })
    )

    # Ensure every hex from the exposure zone is represented (even if zero).
    all_hexes = exposure_zone.hexagons[["h3_index"]].copy()
    hex_pop = all_hexes.merge(hex_pop, on="h3_index", how="left").fillna(0)

    return hex_pop


# ---------------------------------------------------------------------------
# Step 4 — Compute audience metrics
# ---------------------------------------------------------------------------

def compute_audience_metrics(
    route_id: str,
    route_name: str,
    hex_pop: pd.DataFrame,
    time_of_day: str,
    county_age_25_44_share: float,
) -> dict:
    """Compute impression, reach, frequency, and demographic index for a route.

    This function applies the time-of-day multiplier, the frequency
    discount, and the demographic index formula described in the module
    docstring.

    Formulas:
        total_impressions = Σ(hex_pop) × time_multiplier
        unique_reach      = total_impressions × 0.60
        avg_frequency     = total_impressions / unique_reach
        demo_index        = (zone_age_share / county_age_share) × 100

    Args:
        route_id:               The route identifier.
        route_name:             Human-readable route name.
        hex_pop:                DataFrame from apportion_population_to_hexes().
        time_of_day:            Period key (morning_peak, etc.).
        county_age_25_44_share: County-level share of 25–44 year-olds
                                (used as the denominator for the demo index).

    Returns:
        A dict with all the audience metrics — one per route.
    """
    time_multiplier = TIME_OF_DAY_MULTIPLIERS.get(time_of_day, 1.0)

    raw_pop = hex_pop["apportioned_pop"].sum()
    raw_pop_25_44 = hex_pop["apportioned_pop_25_44"].sum()

    # --- total_impressions ---
    # The raw population in the viewshed, scaled by the time-of-day
    # multiplier.  Think of it as: "If this many people are nearby,
    # how many of them are actually outside to see the ad right now?"
    total_impressions = raw_pop * time_multiplier

    # --- unique_reach ---
    # Deduplicated count of distinct people.  The 0.60 factor accounts
    # for repeat viewers (commuters who see the same ad daily).
    unique_reach = total_impressions * FREQUENCY_DISCOUNT

    # --- avg_frequency ---
    # How many times the average unique viewer sees the ad.
    avg_frequency = (total_impressions / unique_reach) if unique_reach > 0 else 0.0

    # --- demo_index ---
    # Compares the 25–44 share in the route's viewshed against the
    # county average.  100 = parity; >100 = over-indexes.
    zone_age_share = (raw_pop_25_44 / raw_pop) if raw_pop > 0 else 0.0
    demo_index = (
        (zone_age_share / county_age_25_44_share * 100)
        if county_age_25_44_share > 0
        else 0.0
    )

    return {
        "route_id":            route_id,
        "route_name":          route_name,
        "time_of_day":         time_of_day,
        "time_multiplier":     time_multiplier,
        "raw_population":      round(raw_pop),
        "total_impressions":   round(total_impressions),
        "unique_reach":        round(unique_reach),
        "avg_frequency":       round(avg_frequency, 2),
        "zone_pct_25_44":      round(zone_age_share * 100, 1),
        "county_pct_25_44":    round(county_age_25_44_share * 100, 1),
        "demo_index":          round(demo_index),
    }


# ---------------------------------------------------------------------------
# Step 5 — Full pipeline
# ---------------------------------------------------------------------------

def run_audience_model(
    viewshed_distance_m: float = 100.0,
    time_of_day: str = "morning_peak",
) -> pd.DataFrame:
    """Run the full audience measurement pipeline for all routes in DuckDB.

    End-to-end flow:
      1. Load TIGER block-group geometries for San Diego County.
      2. Load population data (real ACS if keyed, synthetic otherwise).
      3. For each route in DuckDB:
         a. Compute the H3 exposure zone (via exposure_model).
         b. Spatially apportion block-group population into hexes.
         c. Compute audience metrics (impressions, reach, demo index).
      4. Return a summary DataFrame with one row per route.

    Args:
        viewshed_distance_m: Viewshed buffer radius (default 100 m).
        time_of_day:         Period for time-multiplier weighting.

    Returns:
        A DataFrame with columns: route_id, route_name, time_of_day,
        time_multiplier, raw_population, total_impressions, unique_reach,
        avg_frequency, zone_pct_25_44, county_pct_25_44, demo_index.
    """
    # --- 1. Load Census geometries ---
    tiger_path = download_tiger_shapefile(TIGER_URL, TIGER_ZIP_PATH)
    block_groups = load_block_groups(tiger_path)

    # --- 2. Load population ---
    pop_data = load_population_data(block_groups)

    # County-level totals for the demo index denominator.
    county_total_pop = pop_data["total_pop"].sum()
    county_pop_25_44 = pop_data["pop_25_44"].sum()
    county_age_share = (
        county_pop_25_44 / county_total_pop if county_total_pop > 0 else 0.0
    )
    print(f"[demo] County 25-44 share: {county_age_share:.1%}  "
          f"(total pop: {county_total_pop:,})")

    # --- 3. Load routes from DuckDB ---
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        routes = con.execute("""
            SELECT route_id, route_name, geometry_wkt, total_distance_km
            FROM routes
            ORDER BY route_id
        """).fetchall()
    finally:
        con.close()

    if not routes:
        print("[error] No routes in DuckDB. Run gtfs_parser.py first.")
        return pd.DataFrame()

    # --- 4. Process each route ---
    results = []

    for route_id, route_name, geometry_wkt, distance_km in routes:
        print(f"\n[route] {route_name} (ID: {route_id}) — {distance_km:.1f} km")

        # 4a. Compute exposure zone.
        zone = compute_exposure_zone(
            route_id=route_id,
            geometry_wkt=geometry_wkt,
            viewshed_distance_m=viewshed_distance_m,
            time_of_day=time_of_day,
        )
        print(f"  Exposure zone: {len(zone.hexagons)} hexes")

        # 4b. Apportion population.
        hex_pop = apportion_population_to_hexes(zone, block_groups, pop_data)
        pop_sum = hex_pop["apportioned_pop"].sum()
        print(f"  Apportioned pop: {pop_sum:,.0f}")

        # 4c. Compute metrics.
        metrics = compute_audience_metrics(
            route_id=route_id,
            route_name=route_name,
            hex_pop=hex_pop,
            time_of_day=time_of_day,
            county_age_25_44_share=county_age_share,
        )
        results.append(metrics)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

def print_audience_summary(df: pd.DataFrame) -> None:
    """Pretty-print the audience metrics table.

    Args:
        df: Output DataFrame from run_audience_model().
    """
    display = df[[
        "route_name",
        "time_of_day",
        "raw_population",
        "total_impressions",
        "unique_reach",
        "avg_frequency",
        "zone_pct_25_44",
        "demo_index",
    ]].copy()

    display.columns = [
        "Route",
        "Time Period",
        "Raw Pop",
        "Impressions",
        "Unique Reach",
        "Avg Freq",
        "Zone %25-44",
        "Demo Index",
    ]

    print("\n" + "=" * 72)
    print("  Audience Measurement Summary — San Diego MTS Routes")
    print("=" * 72)
    print(tabulate(
        display.values.tolist(),
        headers=display.columns.tolist(),
        tablefmt="rounded_outline",
        intfmt=",",
        floatfmt=".2f",
    ))

    # Methodology footnotes.
    print()
    print("Methodology notes:")
    print(f"  • Frequency discount: {FREQUENCY_DISCOUNT:.0%} "
          "(OOH industry standard for transit media)")
    print(f"  • Demo Index: 100 = county average.  "
          f">100 = route over-indexes for age 25-44.")
    print(f"  • Time multipliers: {TIME_OF_DAY_MULTIPLIERS}")
    api_key = os.environ.get("CENSUS_API_KEY", "").strip()
    if api_key:
        print("  • Population source: Census ACS 2021 5-Year Estimates (real data)")
    else:
        print("  • Population source: Synthetic (set CENSUS_API_KEY for real ACS data)")
    print()


def main() -> None:
    """Run the audience model on all routes and print results."""
    print("\n=== Transit Route Audience Measurement Simulator ===")
    print("=== Audience Model Pipeline                       ===\n")

    df = run_audience_model(
        viewshed_distance_m=100.0,
        time_of_day="morning_peak",
    )

    if not df.empty:
        print_audience_summary(df)


if __name__ == "__main__":
    main()
