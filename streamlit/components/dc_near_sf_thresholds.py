"""
dc_near_sf_thresholds.py
─────────────────────────────────────────────────────────────────────────────
Component 2a — Number of data centers within 0.5, 1, 3, 5 miles of any
Superfund site. Mirrors Dashboard notebook (04) Component 2a.

Altair / ``st.altair_chart`` — inherits the app theme; supporting-context
counterpart to the pre/post *rate* chart in
``proximity_rate_by_threshold.py``.
─────────────────────────────────────────────────────────────────────────────
"""
import altair as alt
import pandas as pd
import streamlit as st

from constants import DISTANCE_THRESHOLDS_MI, NEAR_SF_COL
from viz import INK, MOSS, configure_altair


def render(dc_gdf) -> None:
    """
    Render a bar chart of DC counts within each distance threshold.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain the ``near_sf_*mi`` binary flag
        columns for every threshold in ``DISTANCE_THRESHOLDS_MI``.

    Returns
    -------
    None
        Writes the chart directly into the current Streamlit page.
    """
    configure_altair()

    order = [f"{t:g} mi" for t in DISTANCE_THRESHOLDS_MI]
    df = pd.DataFrame([
        {"threshold": f"{t:g} mi", "count": int(dc_gdf[NEAR_SF_COL[t]].sum())}
        for t in DISTANCE_THRESHOLDS_MI
    ])

    x = alt.X("threshold:N", sort=order,
              title="Distance to nearest Superfund site",
              axis=alt.Axis(labelAngle=0))

    bars = alt.Chart(df).mark_bar(color=MOSS).encode(
        x=x,
        y=alt.Y("count:Q", title="Data centers"),
        tooltip=[
            alt.Tooltip("threshold:N", title="Within"),
            alt.Tooltip("count:Q", title="Data centers", format=","),
        ],
    )
    labels = alt.Chart(df).mark_text(dy=-4, fontSize=10, color=INK).encode(
        x=x, y="count:Q", text=alt.Text("count:Q", format=","),
    )

    st.altair_chart(
        (bars + labels).properties(
            width="container", height=300,
            title="Data centers within X miles of a Superfund site",
        )
    )
