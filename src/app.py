"""
app.py
======
Streamlit dashboard for the Transit Route Audience Measurement Simulator.

Visualises H3 exposure zones and audience metrics for San Diego MTS
transit routes.  All heavy computation (Census data loading, spatial
joins) is cached across reruns so the UI stays responsive.

Run with:
    streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import h3
import pandas as pd
import pydeck as pdk
import streamlit as st
from shapely import wkt

# ---------------------------------------------------------------------------
# Ensure the src/ directory is on the import path so we can import our
# modules regardless of where Streamlit is launched from.
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).parent.resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from audience_model import (
    FREQUENCY_DISCOUNT,
    TIME_OF_DAY_MULTIPLIERS,
    TIGER_URL,
    TIGER_ZIP_PATH,
    apportion_population_to_hexes,
    compute_audience_metrics,
    download_tiger_shapefile,
    load_block_groups,
    load_population_data,
)
from exposure_model import compute_exposure_zone

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DB_PATH = Path(__file__).parent.parent / "data" / "routes.duckdb"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Transit Audience Simulator",
    page_icon=":bus:",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached data loaders
#
# These functions are decorated with @st.cache_data / @st.cache_resource so
# the expensive I/O and spatial operations only run once per session (or
# when their input parameters change).
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading routes from DuckDB...")
def load_routes() -> pd.DataFrame:
    """Read all parsed routes from the DuckDB database."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        df = con.execute("""
            SELECT route_id, route_name, geometry_wkt,
                   stop_count, total_distance_km
            FROM routes
            ORDER BY route_id
        """).fetchdf()
    finally:
        con.close()
    return df


@st.cache_data(show_spinner="Loading Census block groups (first run takes ~30 s)...")
def load_census_data() -> tuple:
    """Download TIGER shapefile, load block groups, and load population.

    Returns:
        (block_groups GeoDataFrame, pop_data DataFrame, county_age_share float)
    """
    tiger_path = download_tiger_shapefile(TIGER_URL, TIGER_ZIP_PATH)
    block_groups = load_block_groups(tiger_path)
    pop_data = load_population_data(block_groups)

    county_total = pop_data["total_pop"].sum()
    county_25_44 = pop_data["pop_25_44"].sum()
    county_age_share = county_25_44 / county_total if county_total > 0 else 0.0

    return block_groups, pop_data, county_age_share


@st.cache_data(
    show_spinner="Computing exposure zone and audience metrics...",
    hash_funcs={str: hash},
)
def compute_for_route(
    route_id: str,
    route_name: str,
    geometry_wkt: str,
    viewshed_m: float,
    time_of_day: str,
    _bg_hash: str,
) -> dict:
    """Run the full exposure + audience pipeline for one route.

    The _bg_hash parameter is a cache-busting key derived from the Census
    data — it ensures we recompute when the underlying data changes, but
    otherwise Streamlit's cache returns the previous result instantly.

    Returns a dict containing:
        hex_data:  list of dicts (one per hex) for pydeck rendering
        metrics:   audience metrics dict
        route_coords: list of [lng, lat] for the route polyline
    """
    block_groups, pop_data, county_age_share = load_census_data()

    # 1. Exposure zone
    zone = compute_exposure_zone(
        route_id=route_id,
        geometry_wkt=geometry_wkt,
        viewshed_distance_m=viewshed_m,
        time_of_day=time_of_day,
    )

    # 2. Population apportionment
    hex_pop = apportion_population_to_hexes(zone, block_groups, pop_data)

    # 3. Audience metrics
    metrics = compute_audience_metrics(
        route_id=route_id,
        route_name=route_name,
        hex_pop=hex_pop,
        time_of_day=time_of_day,
        county_age_25_44_share=county_age_share,
    )

    # 4. Build hex polygons for pydeck H3HexagonLayer
    hex_data = []
    for _, row in zone.hexagons.iterrows():
        h3_idx = row["h3_index"]
        pop_row = hex_pop[hex_pop["h3_index"] == h3_idx]
        pop_val = int(pop_row["apportioned_pop"].iloc[0]) if len(pop_row) else 0

        hex_data.append({
            "h3_index": h3_idx,
            "population": pop_val,
        })

    # 5. Route polyline coordinates
    geom = wkt.loads(geometry_wkt)
    route_coords = [[c[0], c[1]] for c in geom.coords]

    return {
        "hex_data": hex_data,
        "metrics": metrics,
        "route_coords": route_coords,
    }


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.sidebar.title("Controls")

routes_df = load_routes()

if routes_df.empty:
    st.error(
        "No routes found in DuckDB. "
        "Run `python src/gtfs_parser.py` first to ingest GTFS data."
    )
    st.stop()

# Build display labels: "Blue Line (25.4 km, 34 stops)"
route_labels = {
    row["route_id"]: (
        f"{row['route_name']}  "
        f"({row['total_distance_km']:.1f} km, {row['stop_count']} stops)"
    )
    for _, row in routes_df.iterrows()
}

selected_route_id = st.sidebar.selectbox(
    "Route",
    options=list(route_labels.keys()),
    format_func=lambda rid: route_labels[rid],
)

viewshed_m = st.sidebar.slider(
    "Viewshed distance (m)",
    min_value=50,
    max_value=200,
    value=100,
    step=10,
    help="How far from the route an ad can be seen. Larger = more hexes.",
)

time_labels = {
    "morning_peak":    "Morning Peak (7-9 AM)",
    "midday":          "Midday (11 AM-1 PM)",
    "afternoon_peak":  "Afternoon Peak (4-6 PM)",
    "evening":         "Evening (7-9 PM)",
}

time_of_day = st.sidebar.selectbox(
    "Time of day",
    options=list(time_labels.keys()),
    format_func=lambda k: time_labels[k],
)

st.sidebar.divider()
st.sidebar.caption(
    f"Time multipliers: "
    + ", ".join(f"{k}={v}" for k, v in TIME_OF_DAY_MULTIPLIERS.items())
)

# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

sel = routes_df[routes_df["route_id"] == selected_route_id].iloc[0]

# _bg_hash is a lightweight cache key so that if Census data were to reload
# we'd recompute.  In practice it only changes if you delete the TIGER file.
_bg_hash = f"{TIGER_ZIP_PATH.stat().st_size if TIGER_ZIP_PATH.exists() else 0}"

result = compute_for_route(
    route_id=sel["route_id"],
    route_name=sel["route_name"],
    geometry_wkt=sel["geometry_wkt"],
    viewshed_m=float(viewshed_m),
    time_of_day=time_of_day,
    _bg_hash=_bg_hash,
)

metrics = result["metrics"]
hex_data = result["hex_data"]
route_coords = result["route_coords"]

# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------

st.title("Transit Route Audience Measurement")
st.caption(f"San Diego MTS  |  Route **{sel['route_name']}**  "
           f"|  {sel['total_distance_km']:.1f} km  "
           f"|  {sel['stop_count']} stops")

# ---------------------------------------------------------------------------
# Section A — Route Map
# ---------------------------------------------------------------------------

st.subheader("Exposure Zone Map")

# Centre the map on the route's midpoint.
mid_idx = len(route_coords) // 2
view_lat = route_coords[mid_idx][1]
view_lng = route_coords[mid_idx][0]

# Hex layer — semi-transparent fill coloured by population density.
hex_layer = pdk.Layer(
    "H3HexagonLayer",
    data=hex_data,
    get_hexagon="h3_index",
    extruded=False,
    filled=True,
    stroked=True,
    get_fill_color="[66, 135, 245, 100]",
    get_line_color="[66, 135, 245, 200]",
    line_width_min_pixels=1,
    pickable=True,
    auto_highlight=True,
)

# Route polyline layer.
route_layer = pdk.Layer(
    "PathLayer",
    data=[{"path": route_coords}],
    get_path="path",
    get_color="[220, 53, 69]",
    width_min_pixels=3,
    get_width=5,
)

view_state = pdk.ViewState(
    latitude=view_lat,
    longitude=view_lng,
    zoom=11,
    pitch=0,
)

deck = pdk.Deck(
    layers=[hex_layer, route_layer],
    initial_view_state=view_state,
    tooltip={
        "html": (
            "<b>H3:</b> {h3_index}<br>"
            "<b>Est. population:</b> {population}"
        ),
        "style": {
            "backgroundColor": "steelblue",
            "color": "white",
            "fontSize": "13px",
        },
    },
    map_style="mapbox://styles/mapbox/light-v10",
)

st.pydeck_chart(deck, use_container_width=True, height=480)


# ---------------------------------------------------------------------------
# Section B — Audience Metrics Panel
# ---------------------------------------------------------------------------

st.subheader("Audience Metrics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Impressions", f"{metrics['total_impressions']:,}")
    st.caption(
        f"Estimated ad viewings during **{time_labels[time_of_day].lower()}** "
        f"({metrics['time_multiplier']}x multiplier applied to "
        f"{metrics['raw_population']:,} people in the viewshed)."
    )

with col2:
    st.metric("Unique Reach", f"{metrics['unique_reach']:,}")
    st.caption(
        f"Distinct people reached (impressions x "
        f"{FREQUENCY_DISCOUNT:.0%} frequency discount — "
        f"some viewers see the ad more than once)."
    )

with col3:
    st.metric("Avg Frequency", f"{metrics['avg_frequency']:.2f}x")
    st.caption(
        "Average times each unique viewer sees the ad. "
        "Higher frequency means more repeat exposure."
    )

with col4:
    demo_idx = metrics["demo_index"]
    if demo_idx > 100:
        delta_label = f"+{demo_idx - 100}% vs county"
        delta_color = "normal"
    elif demo_idx < 100:
        delta_label = f"{demo_idx - 100}% vs county"
        delta_color = "inverse"
    else:
        delta_label = "At county average"
        delta_color = "off"
    st.metric("Demo Index (25-44)", str(demo_idx), delta=delta_label,
              delta_color=delta_color)
    zone_pct = metrics["zone_pct_25_44"]
    county_pct = metrics["county_pct_25_44"]
    if demo_idx >= 100:
        st.caption(
            f"This route **over-indexes** by {demo_idx - 100}% for adults "
            f"25-44 vs San Diego County "
            f"(zone: {zone_pct}%, county: {county_pct}%)."
        )
    else:
        st.caption(
            f"This route **under-indexes** by {100 - demo_idx}% for adults "
            f"25-44 vs San Diego County "
            f"(zone: {zone_pct}%, county: {county_pct}%)."
        )


# ---------------------------------------------------------------------------
# Section C — Methodology Note
# ---------------------------------------------------------------------------

with st.expander("Methodology", expanded=False):
    st.markdown("""
### How this simulator works

This tool estimates how many people could see an outdoor advertisement
placed along a San Diego MTS transit route.  Here's how each piece fits
together:

#### 1. Exposure Zone
We take the route's geographic path and expand it outward by the
**viewshed distance** you selected in the sidebar (default: 100 m).
This creates a corridor — the area within which a person on the street
could realistically see a bus or trolley ad.

That corridor is then divided into **H3 hexagons** (a global hexagonal
grid system at resolution 9, where each cell is roughly city-block
sized — about 200 m across).  Hexagons are used because they tile
uniformly with equal-area cells, making population estimates more
consistent than irregular Census boundaries.

#### 2. Population Estimation
Each hex overlaps one or more **Census block groups** (geographic areas
of 600–3,000 people defined by the U.S. Census Bureau).  We estimate
the population inside each hex using **areal apportionment**:

> *hex population = block group population × (overlap area / total block group area)*

This assumes people are spread evenly within a block group — a standard
simplification when building-level data is not available.

#### 3. Time-of-Day Adjustment
Not everyone in the viewshed is outside at every hour.  We apply a
multiplier based on the time period you selected:

| Period | Multiplier | Rationale |
|--------|-----------|-----------|
| Morning Peak (7–9 AM) | 1.3x | Heavy commuter foot traffic |
| Midday (11 AM–1 PM) | 0.8x | Most people are indoors at work |
| Afternoon Peak (4–6 PM) | 1.2x | Return commute, slightly less than morning |
| Evening (7–9 PM) | 0.9x | Moderate leisure foot traffic |

#### 4. Audience Metrics

- **Total Impressions** = population in viewshed × time multiplier
- **Unique Reach** = impressions × 60%.  The 60% "frequency discount"
  accounts for repeat viewers (e.g. daily commuters who see the same ad
  every day).  This is a standard OOH industry assumption from
  Geopath / OAAA guidelines.
- **Avg Frequency** = impressions ÷ unique reach (≈ 1.67x with the 60%
  discount)
- **Demo Index** = (% adults 25–44 in the route's viewshed) ÷
  (% adults 25–44 countywide) × 100.  A value of 100 means the route
  matches the county average for that age group.  Above 100 means the
  route over-indexes (reaches a higher share of 25–44-year-olds than
  the county overall).

#### Data Sources

- **Route geometries**: San Diego MTS GTFS feed (shapes.txt)
- **Block-group boundaries**: U.S. Census TIGER/Line Shapefiles (2020)
- **Population data**: Census ACS 2021 5-Year Estimates when a
  `CENSUS_API_KEY` is set; otherwise synthetic estimates calibrated to
  San Diego County's actual 3.3 million population
""")
