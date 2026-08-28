"""
top_sf_by_nearby_dc.py
─────────────────────────────────────────────────────────────────────────────
Component 4 — Top N Superfund sites by number of data centers within 1
mile, stacked by ``dashboard_status`` or filtered to a single status.
Surfaces the site-level case studies (e.g. the Silicon Valley
semiconductor-contamination cluster).

Counts are computed from ``dc_gdf`` (each data center attributed to its
single ``nearest_sf_name`` when ``near_sf_1mi == 1``), so the breakdown
uses the canonical five ``dashboard_status`` values. ``sf_gdf`` is used
only to label each site with its state.
─────────────────────────────────────────────────────────────────────────────
"""
from typing import Optional

import altair as alt
import streamlit as st

from viz import STATUS_COLORS, configure_altair, scale_for

ALL_STATUSES = "All"


def render(dc_gdf, sf_gdf, status: Optional[str] = None, top_n: int = 15) -> None:
    """
    Render a horizontal bar chart of the top-N Superfund sites by nearby
    data center count (within 1 mile).

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``near_sf_1mi``,
        ``nearest_sf_name`` and ``dashboard_status``.
    sf_gdf : geopandas.GeoDataFrame
        Superfund site polygons — used only for the ``SITE_NAME`` →
        ``STATE_CODE`` label lookup.
    status : str, optional
        ``"All"`` stacks every status; a single ``dashboard_status`` shows
        only that slice. ``None`` shows a radio.
    top_n : int, default 15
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
            horizontal=True, key="top_sf_by_nearby_dc",
        )

    near = dc_gdf[
        (dc_gdf["near_sf_1mi"] == 1) & dc_gdf["nearest_sf_name"].notna()
    ].copy()
    if status != ALL_STATUSES:
        near = near[near["dashboard_status"] == status]
    if near.empty:
        st.info(f"No data centers within 1 mile of a Superfund site for status: {status}.")
        return

    counts = (
        near.groupby(["nearest_sf_name", "dashboard_status"], as_index=False)
        .size().rename(columns={"size": "count"})
    )
    totals = (
        counts.groupby("nearest_sf_name")["count"].sum()
        .sort_values(ascending=False)
    )
    keep = totals.head(top_n).index.tolist()
    counts = counts[counts["nearest_sf_name"].isin(keep)].copy()

    state_lookup = (
        sf_gdf.dropna(subset=["SITE_NAME"])
        .assign(STATE_CODE=lambda d: d["STATE_CODE"].astype(str).str.strip())
        .drop_duplicates("SITE_NAME")
        .set_index("SITE_NAME")["STATE_CODE"]
        .to_dict()
    )

    def _label(name: str) -> str:
        state = state_lookup.get(name, "")
        base = name[:35].rstrip()
        return f"{base} ({state})" if state else base

    counts["site_label"] = counts["nearest_sf_name"].map(_label)
    counts["total"] = counts["nearest_sf_name"].map(totals)
    label_order = [_label(n) for n in keep]

    statuses = [s for s in STATUS_COLORS if s in set(counts["dashboard_status"])]

    chart = alt.Chart(counts).mark_bar().encode(
        y=alt.Y("site_label:N", title=None, sort=label_order),
        x=alt.X("count:Q", title="Data centers within 1 mile", stack="zero"),
        color=alt.Color("dashboard_status:N", sort=statuses, title="Status",
                        scale=scale_for({s: STATUS_COLORS[s] for s in statuses}),
                        legend=alt.Legend(orient="bottom")
                        if status == ALL_STATUSES else None),
        tooltip=[
            alt.Tooltip("site_label:N", title="Site"),
            alt.Tooltip("dashboard_status:N", title="Status"),
            alt.Tooltip("count:Q", title="Data centers", format=","),
            alt.Tooltip("total:Q", title="Site total", format=","),
        ],
    ).properties(
        width="container",
        height=max(300, 26 * len(keep)),
        title=f"Top {len(keep)} Superfund sites by nearby data centers (within 1 mile)",
    )

    st.altair_chart(chart)
