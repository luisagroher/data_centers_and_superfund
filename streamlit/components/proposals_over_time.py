"""
proposals_over_time.py
─────────────────────────────────────────────────────────────────────────────
TS Component 1 / 1b — Monthly data center counts over time with the EO
cutoff marked.

- "All" shows monthly bars stacked by dashboard status.
- A specific status collapses to a single-colour bar chart.

Altair / ``st.altair_chart`` — inherits the app theme.
─────────────────────────────────────────────────────────────────────────────
"""
import altair as alt
import streamlit as st

from viz import STATUS_COLORS, configure_altair, eo_rule, scale_for


def render(dc_gdf) -> None:
    """
    Render monthly data center counts over time with the EO cutoff marked.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``date_created`` and
        ``dashboard_status`` columns.

    Returns
    -------
    None
        Writes the chart directly into the current Streamlit page.
    """
    configure_altair()

    status_options = ["All"] + list(STATUS_COLORS.keys())
    status = st.radio(
        "Status", status_options, horizontal=True, key="proposals_over_time",
    )

    dc = dc_gdf.dropna(subset=["date_created"]).copy()
    dc["month"] = dc["date_created"].dt.to_period("M").dt.to_timestamp()

    if status != "All":
        dc = dc[dc["dashboard_status"] == status]
        if dc.empty:
            st.info(f"No data centers found with status: {status}")
            return

    monthly = (
        dc.groupby(["month", "dashboard_status"]).size()
        .reset_index(name="count")
    )
    if monthly.empty:
        st.info("No data centers with valid creation dates.")
        return

    status_domain = [s for s in STATUS_COLORS if s in set(monthly["dashboard_status"])]

    bars = alt.Chart(monthly).mark_bar().encode(
        x=alt.X("yearmonth(month):T", title="Month"),
        y=alt.Y("count:Q", title="Data centers", stack="zero"),
        color=alt.Color(
            "dashboard_status:N", sort=status_domain, title="Status",
            scale=scale_for({s: STATUS_COLORS[s] for s in status_domain}),
            legend=None if status != "All" else alt.Legend(orient="top-left", title=None),
        ),
        tooltip=[
            alt.Tooltip("yearmonth(month):T", title="Month"),
            alt.Tooltip("dashboard_status:N", title="Status"),
            alt.Tooltip("count:Q", title="Data centers", format=","),
        ],
    )

    title = "Data center proposals over time" if status == "All" \
        else f"{status} data centers over time"

    st.altair_chart(
        (bars + eo_rule()).properties(width="container", height=340, title=title)
    )
