"""
state_proximity_ranking.py
─────────────────────────────────────────────────────────────────────────────
"Which states carry the most" chart for "Regional Effects".

States ranked by the number of data centers within a chosen distance
(default 1 mile) of a Superfund site, as horizontal bars stacked by
``dashboard_status`` (Proposed / Under Construction / Operational /
Expanding / Inactive).

The stack matters: Georgia tops the list but most of those are already
*Operational* — legacy industrial geography — whereas states like
California carry more *Proposed*, i.e. the post-EO shift.
``top_states_by_status.py`` ranks by total DC count regardless of
Superfund proximity; this is the proximity cut.
─────────────────────────────────────────────────────────────────────────────
"""
import altair as alt
import streamlit as st

from constants import NEAR_SF_COL
from viz import STATUS_COLORS, configure_altair, scale_for


def render(dc_gdf, radius_mi: float = 1, top_n: int = 15) -> None:
    """
    Render a stacked horizontal bar chart of the top-N states by count of
    data centers near a Superfund site.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``state``, ``dashboard_status``
        and the ``near_sf_*mi`` flag column for ``radius_mi``.
    radius_mi : float, default 1
        Distance threshold (one of ``NEAR_SF_COL``).
    top_n : int, default 15
        Number of states to show.

    Returns
    -------
    None
        Writes the chart directly into the current Streamlit page.
    """
    configure_altair()
    near_col = NEAR_SF_COL[radius_mi]

    near = dc_gdf[(dc_gdf[near_col] == 1) & dc_gdf["state"].notna()].copy()
    if near.empty:
        st.info(f"No data centers within {radius_mi:g} mile(s) of a Superfund site.")
        return

    counts = (
        near.groupby(["state", "dashboard_status"], as_index=False).size()
        .rename(columns={"size": "count"})
    )
    totals = counts.groupby("state")["count"].sum().sort_values(ascending=False)
    keep = totals.head(top_n).index.tolist()
    counts = counts[counts["state"].isin(keep)]
    counts["total"] = counts["state"].map(totals)

    statuses = [s for s in STATUS_COLORS if s in set(counts["dashboard_status"])]
    dist_label = f"{radius_mi:g} mile{'s' if radius_mi != 1 else ''}"

    chart = alt.Chart(counts).mark_bar().encode(
        y=alt.Y("state:N", title=None, sort=keep),
        x=alt.X("count:Q",
                title=f"Data centers within {dist_label} of a Superfund site",
                stack="zero"),
        color=alt.Color("dashboard_status:N", sort=statuses, title="Status",
                        scale=scale_for({s: STATUS_COLORS[s] for s in statuses}),
                        legend=alt.Legend(orient="bottom")),
        tooltip=[
            alt.Tooltip("state:N", title="State"),
            alt.Tooltip("dashboard_status:N", title="Status"),
            alt.Tooltip("count:Q", title="Data centers", format=","),
            alt.Tooltip("total:Q", title="State total", format=","),
        ],
    ).properties(
        width="container",
        height=max(300, 26 * len(keep)),
        title=f"Top {len(keep)} states by data centers within {dist_label} of a Superfund site",
    )

    st.altair_chart(chart)
