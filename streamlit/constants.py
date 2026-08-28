"""
constants.py
─────────────────────────────────────────────────────────────────────────────
Shared constants for the Streamlit app.

Holds
─────
- File paths for the processed GeoPackages
- CRS used for distance / buffer operations
- Dashboard status mapping and palette
- UI defaults (distance thresholds, default radius)

Notes
─────
``dashboard_status`` is the canonical status column for the app — five
values: Proposed, Under Construction, Operational, Expanding, Inactive.
It is derived from the raw ``status`` column via ``DASHBOARD_STATUS_MAP``
in ``data_loader.py`` and is what Map Explorer and every status-aware
visualisation reads. (The upstream ``status_group`` column now carries the
same five values, but the app standardises on ``dashboard_status``.)
─────────────────────────────────────────────────────────────────────────────
"""
import pandas as pd

from src.tufte_style import COLORS

# ── PATHS ────────────────────────────────────────────────────
_DAGSHUB_BASE = (
    "https://dagshub.com/luisagroher/data_centers_and_superfund"
    "/raw/main/data/processed"
)
DC_PATH = f"{_DAGSHUB_BASE}/data_center_features.gpkg"
SF_PATH = f"{_DAGSHUB_BASE}/superfund_features.gpkg"

# ── CRS ──────────────────────────────────────────────────────
CRS_WGS84       = "EPSG:4326"
CRS_METRIC      = "EPSG:5070"
METERS_PER_MILE = 1609.34

# ── DASHBOARD STATUS ─────────────────────────────────────────
DASHBOARD_STATUS_MAP = {
    "Proposed":                              "Proposed",
    "Approved/Permitted/Under Construction": "Under Construction",
    "Operating":                             "Operational",
    "Expanding":                             "Expanding",
    "Cancelled":                             "Inactive",
    "Suspended":                             "Inactive",
    "Unknown":                               "Inactive",
}

# Canonical five-value status palette (legacy flat-UI colours; the Altair
# charts use the earthy STATUS_COLORS in viz.py instead). Order here is the
# canonical display order for status-broken-out charts.
DASHBOARD_STATUS_PALETTE = {
    "Proposed":           COLORS["proposed"],
    "Under Construction": COLORS["post_eo"],
    "Operational":        COLORS["operating"],
    "Expanding":          COLORS["superfund"],
    "Inactive":           COLORS["neutral"],
}

SUPERFUND_COLOR = COLORS["superfund"]

# Maps a distance threshold (miles) to its ``near_sf_*`` flag column on the
# data center GeoDataFrame.
NEAR_SF_COL = {
    0.5: "near_sf_0_5mi",
    1:   "near_sf_1mi",
    3:   "near_sf_3mi",
    5:   "near_sf_5mi",
}

# ── EXECUTIVE ORDER ──────────────────────────────────────────
EO_DATE = pd.Timestamp("2025-07-23")

# ── UI DEFAULTS ──────────────────────────────────────────────
DISTANCE_THRESHOLDS_MI = [0.5, 1, 3, 5]
DEFAULT_RADIUS_MI      = 1
