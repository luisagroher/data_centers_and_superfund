"""
cumulative_proposals.py
─────────────────────────────────────────────────────────────────────────────
TS Component 4 — Cumulative data center proposals over time, filtered to a
user-selected distance from a Superfund site, with one line per dashboard
status (or a single line when a specific status is chosen).

The radius slider controls which ``near_sf_*mi`` flag column defines
"nearby" — ``"5+"`` is the complement of ``near_sf_5mi`` (farther than 5
miles from any Superfund site).

Altair / ``st.altair_chart`` — inherits the app theme.
─────────────────────────────────────────────────────────────────────────────
"""
import altair as alt
import streamlit as st

from constants import DEFAULT_RADIUS_MI, DISTANCE_THRESHOLDS_MI, NEAR_SF_COL
from viz import STATUS_COLORS, configure_altair, eo_rule, scale_for

ALL_STATUSES = "All"
_RADIUS_OPTIONS = [*DISTANCE_THRESHOLDS_MI, "5+"]


def _near_sf_mask(dc, radius_mi):
    """Boolean mask for rows within (or, for ``"5+"``, beyond) the radius."""
    if radius_mi == "5+":
        return dc["near_sf_5mi"] == 0
    return dc[NEAR_SF_COL[radius_mi]] == 1


def _radius_label(radius_mi) -> str:
    if radius_mi == "5+":
        return "More Than 5 Miles"
    return f"{radius_mi} Mile{'s' if radius_mi != 1 else ''}"


def _radius_phrase(radius_mi) -> str:
    if radius_mi == "5+":
        return "More Than 5 Miles from"
    return f"Within {_radius_label(radius_mi)} of"


def render(dc_gdf) -> None:
    """
    Render cumulative data center counts over time, filtered to a chosen
    distance from a Superfund site and (optionally) a single status.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``date_created``,
        ``dashboard_status``, and the ``near_sf_*mi`` flag columns.

    Returns
    -------
    None
        Writes the chart directly into the current Streamlit page.
    """
    configure_altair()

    radius_mi = st.select_slider(
        "Radius (miles)", options=_RADIUS_OPTIONS, value=DEFAULT_RADIUS_MI,
        key="cumulative_proposals_radius",
    )
    status_options = [ALL_STATUSES] + list(STATUS_COLORS.keys())
    status = st.radio(
        "Status", status_options, horizontal=True,
        key="cumulative_proposals_status",
    )

    dc = dc_gdf.dropna(subset=["date_created"]).copy()
    dc = dc[_near_sf_mask(dc, radius_mi)]
    if status != ALL_STATUSES:
        dc = dc[dc["dashboard_status"] == status]

    dist_label = _radius_label(radius_mi)
    if dc.empty:
        st.info(
            f"No data centers within {dist_label} of a Superfund site "
            f"for status: {status}."
        )
        return

    dc["month"] = dc["date_created"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        dc.groupby(["month", "dashboard_status"]).size()
        .reset_index(name="count")
    )
    monthly = monthly.sort_values("month")
    monthly["cumulative"] = (
        monthly.groupby("dashboard_status")["count"].cumsum()
    )

    status_domain = [s for s in STATUS_COLORS if s in set(monthly["dashboard_status"])]

    lines = alt.Chart(monthly).mark_line(point=False, strokeWidth=2).encode(
        x=alt.X("yearmonth(month):T", title="Month"),
        y=alt.Y("cumulative:Q", title="Cumulative count"),
        color=alt.Color(
            "dashboard_status:N", sort=status_domain, title="Status",
            scale=scale_for({s: STATUS_COLORS[s] for s in status_domain}),
            legend=None if status != ALL_STATUSES
            else alt.Legend(orient="top-left", title=None),
        ),
        tooltip=[
            alt.Tooltip("yearmonth(month):T", title="Month"),
            alt.Tooltip("dashboard_status:N", title="Status"),
            alt.Tooltip("cumulative:Q", title="Cumulative", format=","),
        ],
    )

    phrase = _radius_phrase(radius_mi)
    title = (
        f"Cumulative data center proposals {phrase.lower()} a Superfund site"
        if status == ALL_STATUSES
        else f"Cumulative {status.lower()} data centers {phrase.lower()} a Superfund site"
    )

    st.altair_chart(
        (lines + eo_rule()).properties(width="container", height=340, title=title)
    )
