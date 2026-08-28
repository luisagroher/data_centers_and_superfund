"""
mw_near_sf.py
─────────────────────────────────────────────────────────────────────────────
Component 6 — Total MW capacity of data centers within 1 mile of each
Superfund site, grouped by ``nearest_sf_name``. A proxy for the power and
cooling-water load each site would take on.

``"All"`` sums every status; a specific status shows only that slice.
Only DCs with ``near_sf_1mi == 1`` and non-null ``mw`` are included.

Altair / ``st.altair_chart`` — inherits the app theme.
─────────────────────────────────────────────────────────────────────────────
"""
from typing import Optional

import altair as alt
import streamlit as st

from viz import MOSS, STATUS_COLORS, configure_altair

ALL_STATUSES = "All"


def render(dc_gdf, status: Optional[str] = None, top_n: int = 20) -> None:
    """
    Render a horizontal bar chart of total MW per Superfund site, for data
    centers within 1 mile of that site.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``near_sf_1mi``, ``mw``,
        ``nearest_sf_name`` and ``dashboard_status``.
    status : str, optional
        ``"All"`` or a single ``dashboard_status``. ``None`` shows a radio.
    top_n : int, default 20
        Number of top sites to display.

    Returns
    -------
    None
        Writes the chart directly into the current Streamlit page.
    """
    configure_altair()

    if status is None:
        status = st.radio(
            "Status", [ALL_STATUSES] + list(STATUS_COLORS.keys()),
            horizontal=True, key="mw_near_sf",
        )

    mask = (dc_gdf["near_sf_1mi"] == 1) & (dc_gdf["mw"].notnull())
    if status != ALL_STATUSES:
        mask &= dc_gdf["dashboard_status"] == status

    mw = (
        dc_gdf.loc[mask].groupby("nearest_sf_name", as_index=False)["mw"].sum()
        .sort_values("mw", ascending=False).head(top_n)
    )
    if mw.empty:
        st.info(
            f"No data centers within 1 mile of a Superfund site for status: {status}"
        )
        return

    color = STATUS_COLORS[status] if status != ALL_STATUSES else MOSS

    chart = alt.Chart(mw).mark_bar(color=color).encode(
        y=alt.Y("nearest_sf_name:N", title=None, sort="-x"),
        x=alt.X("mw:Q", title="Total MW capacity"),
        tooltip=[
            alt.Tooltip("nearest_sf_name:N", title="Superfund site"),
            alt.Tooltip("mw:Q", title="Total MW", format=",.0f"),
        ],
    ).properties(
        width="container",
        height=max(300, 26 * len(mw)),
        title="Total MW of data centers within 1 mile of Superfund sites",
    )

    st.altair_chart(chart)
