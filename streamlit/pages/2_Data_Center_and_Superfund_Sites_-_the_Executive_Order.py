"""
2_Data_Center_and_Superfund_Sites_-_the_Executive_Order.py
─────────────────────────────────────────────────────────────────────────────
Story 1 of 3 — "Data Center and Superfund Sites - the Executive Order": the scale and speed of the AI data center
buildout, and Executive Order 14318 (July 2025) as the inflection point.

Superfund sites are not the subject of this page. It sets the stakes —
how many projects, how fast, and when the pace changed — before the
proximity-to-contamination argument on "The Executive Order".

Ties to the landing page: opening paragraph + "Background: Executive
Order 14318".

Narrative page: in-chart controls should be locked to the values the
story is told at. Components that still render their own radio/slider are
marked TODO(lock) below — the fix is to give the component an optional
parameter and skip the widget when it is passed (see
top_sf_by_nearby_dc / mw_near_sf for the pattern).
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

from components.cumulative_proposals import render as render_cumulative
from components.proposals_over_time import render as render_proposals_over_time
from components.status_summary_header import render as render_status_summary
from data_loader import load_data_centers
from src.tufte_style import define_plot_style
from viz import configure_altair

st.set_page_config(page_title="Data Center and Superfund Sites - the Executive Order", layout="wide")
define_plot_style()
configure_altair()

dc_gdf = load_data_centers()

# ── Framing ──────────────────────────────────────────────────
st.title("Data Center and Superfund Sites - the Executive Order")
st.markdown(
    "TO DO: write an introduction to the main theme / story of this page — the "
    "pace of new proposals after DJT signed the executive order. This page "
    "establishes the pace of new proposals: how many, what pace, when."
)

render_status_summary(dc_gdf)

# ── How fast, and when ───────────────────────────────────────
st.divider()
st.header("How fast, and when")

render_proposals_over_time(dc_gdf)
# TODO(lock): this page is the "Proposed" story — add a `status="Proposed"`
# param to render() and drop the in-chart status radio on narrative pages.

render_cumulative(dc_gdf)
# TODO(lock): "Data Center and Superfund Sites - the Executive Order" is about the *overall* boom, not proximity. Add an
# "All sites" option to the radius control (no near_sf filter) and default to
# it here, so this shows the national cumulative curve. The proximity-filtered
# version of this chart belongs on "The Executive Order".

# ── Takeaway ─────────────────────────────────────────────────
st.divider()
st.header("The takeaway")
st.markdown(
    "> _TODO: one sentence, e.g. \"**N** data centers have been proposed since "
    "the EO — more than in the [period] before it.\"_ Pull the exact figures "
    "from `story.md`."
)
st.page_link(
    "pages/3_The_Executive_Order.py",
    label="**Next: did the surge move toward contaminated land?**",
    icon="📈",
)
