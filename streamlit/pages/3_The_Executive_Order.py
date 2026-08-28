"""
3_The_Executive_Order.py
─────────────────────────────────────────────────────────────────────────────
Story 2 of 3 — "The Executive Order": after Executive Order 14318, AI data
center proposals didn't just multiply (that's "Data Center and Superfund Sites - the Executive Order") — they moved
*closer to contaminated land*, at a higher rate, with the shift starting
~Oct 2025 rather than immediately.

This is the core, newsworthy finding. Keep it to one headline number, the
rate shift, and the timing. Geography and case studies live on the next
page, "Regional Effects".

Ties to the landing page: "Why are data centers being proposed on
Superfund sites a concern?" and the "Before EO / After EO" line under the
map section.

Narrative page: in-chart controls should be locked to the values the
story is told at. Components that still render their own radio/slider are
marked TODO(lock) below.
─────────────────────────────────────────────────────────────────────────────
"""
import sys
from pathlib import Path

STREAMLIT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT  = STREAMLIT_DIR.parent
for _p in (STREAMLIT_DIR, PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import streamlit as st

from components.dc_near_sf_thresholds import render as render_dc_thresholds
from components.eo_kpi_strip import render as render_kpi_strip
from components.eo_rate_by_region import render as render_eo_rate
from components.monthly_proposals_near_sf import render as render_monthly_near_sf
from components.proximity_rate_by_threshold import render as render_proximity_rate
from data_loader import load_data_centers
from src.tufte_style import define_plot_style
from viz import configure_altair

st.set_page_config(page_title="The Executive Order", layout="wide")
define_plot_style()
configure_altair()

dc_gdf = load_data_centers()

# ── Framing ──────────────────────────────────────────────────
st.title("The Executive Order")
st.markdown(
    "TO DO: a paragraph explaining the main story of this page, how the "
    "executive order affected where new sites were proposed"
)

# ── Headline ─────────────────────────────────────────────────
st.divider()
render_kpi_strip(dc_gdf, radius_mi=1)

# ── The rate shift ───────────────────────────────────────────
st.divider()
st.header("The rate shift")
render_proximity_rate(dc_gdf)

render_dc_thresholds(dc_gdf)
st.caption(
    "Supporting context — raw counts of data centers within each distance "
    "band. The rate chart above is the like-for-like comparison; these totals "
    "are dominated by overall growth."
)

# ── When the shift happened ──────────────────────────────────
st.divider()
st.header("When the shift happened")

render_monthly_near_sf(dc_gdf)
# TODO(lock): default `radius_mi=3` and hide the select_slider on narrative
# pages (add an optional `radius_mi` param to render()). The point of this
# chart is the *lag* — the shift starts ~Oct 2025, not at the July EO date.

render_eo_rate(dc_gdf)
# TODO(lock): default radius=3, status="All"; drop the in-chart radio + slider.
# Keep this as the "proposals per day, pre vs post, by region" supporting view;
# the regional *proximity* shift table is a separate NEW component on
# "Regional Effects".

# ── Takeaway ─────────────────────────────────────────────────
st.divider()
st.header("The takeaway")
st.markdown(
    "> _TODO: one sentence, e.g. \"Since the EO, proposals near Superfund "
    "sites are arriving ~2.6× faster, and the share within 3 miles has roughly "
    "doubled.\"_ Confirm figures against `story.md`."
)
st.page_link(
    "pages/4_Regional_Effects.py",
    label="**Next: which regions, states, and sites?**",
    icon="📍",
)
