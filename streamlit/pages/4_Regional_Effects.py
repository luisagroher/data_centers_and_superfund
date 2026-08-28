"""
4_Regional_Effects.py
─────────────────────────────────────────────────────────────────────────────
Story 3 of 3 — "Regional Effects": the shift toward contaminated land is not
evenly spread. It concentrates in particular census regions, particular
states, and particular named Superfund sites — an environmental-justice
story — which is why a growing number of states and towns are moving to
pause data center development.

Ties to the landing page: "Data centers exacerbate environmental justice
concerns" and "What can be done to address these impacts?".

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

from components.mw_near_sf import render as render_mw_near_sf
from components.regional_proximity_shift import render as render_regional_shift
from components.sf_site_labels import render as render_sf_site_labels
from components.state_proximity_ranking import render as render_state_ranking
from components.top_sf_by_nearby_dc import render as render_top_sf
from data_loader import load_data_centers, load_superfund_sites
from src.tufte_style import define_plot_style
from viz import configure_altair

st.set_page_config(page_title="Which regions, states, and sites?", layout="wide")
define_plot_style()
configure_altair()

dc_gdf = load_data_centers()
sf_gdf = load_superfund_sites()

# ── Framing ──────────────────────────────────────────────────
st.title("Which regions, states, and sites?")
st.markdown(
    "Placeholder: some regions are affected by the executive more than other "
    "- this page looks at which regions are most affected"
)

# ── Which regions shifted ────────────────────────────────────
st.divider()
st.header("Which regions shifted")
render_regional_shift(dc_gdf, radius_mi=3)

# ── Which states carry the most ──────────────────────────────
st.divider()
st.header("Which states carry the most")
render_state_ranking(dc_gdf, radius_mi=1, top_n=15)

# ── The sites themselves ─────────────────────────────────────
st.divider()
st.header("The sites themselves")

render_top_sf(dc_gdf, sf_gdf, status="All", top_n=12)
st.caption(
    "Superfund sites with the most data centers proposed within 1 mile. The "
    "top of this list is where the case studies live."
)

render_mw_near_sf(dc_gdf, status="All")
st.caption(
    "Same sites, weighted by planned capacity (MW) rather than project count — "
    "a proxy for the power and cooling-water load each site would take on."
)

render_sf_site_labels(sf_gdf, top_n=12)
# TODO(lock): default `radius_mi=1` and hide the select_slider (add an optional
# `radius_mi` param to render()), so this stays in step with the 1-mile framing
# used above.

# ── What can be done ─────────────────────────────────────────
st.divider()
st.header("What can be done")
st.markdown("Placeholder: paragraph about how they can take action")
st.page_link("app.py", label="Back to the overview", icon="🏠")
