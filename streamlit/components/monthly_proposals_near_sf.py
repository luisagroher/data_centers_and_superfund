"""
monthly_proposals_near_sf.py
─────────────────────────────────────────────────────────────────────────────
TS Component 2 — Monthly share of Proposed data centers within a given
distance threshold of a Superfund site, with bars coloured pre/post EO.
The timing finding: the shift starts ~Oct 2025, not at the July EO date.

Months with fewer than ``min_proposals`` proposals are dropped to avoid
noise from sparse months.

Altair / ``st.altair_chart`` — inherits the app theme.
─────────────────────────────────────────────────────────────────────────────
"""
import altair as alt
import streamlit as st

from constants import DEFAULT_RADIUS_MI, DISTANCE_THRESHOLDS_MI, EO_DATE, NEAR_SF_COL
from viz import EO_COLORS, configure_altair, eo_rule, scale_for


def render(dc_gdf, min_proposals: int = 5) -> None:
    """
    Render monthly share of Proposed DCs within X miles of a Superfund site.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``date_created``,
        ``dashboard_status``, and the ``near_sf_*mi`` flag columns.
    min_proposals : int, default 5
        Minimum number of proposals in a month to include that month.

    Returns
    -------
    None
        Writes the chart directly into the current Streamlit page.
    """
    configure_altair()

    radius_mi = st.select_slider(
        "Radius (miles)", options=DISTANCE_THRESHOLDS_MI, value=DEFAULT_RADIUS_MI,
        key="monthly_proposals_near_sf_radius",
    )
    near_col = NEAR_SF_COL[radius_mi]

    proposed = (
        dc_gdf[dc_gdf["dashboard_status"] == "Proposed"]
        .dropna(subset=["date_created"])
        .copy()
    )
    proposed["month"] = proposed["date_created"].dt.to_period("M").dt.to_timestamp()

    monthly = (
        proposed.groupby("month")
        .agg(total=(near_col, "count"), near_sf=(near_col, "sum"))
        .reset_index()
    )
    monthly = monthly[monthly["total"] >= min_proposals]
    if monthly.empty:
        st.info(
            f"No months with at least {min_proposals} proposals at the "
            f"{radius_mi:g}-mile threshold."
        )
        return

    monthly["pct_near"] = monthly["near_sf"] / monthly["total"] * 100
    monthly["period"] = monthly["month"].apply(
        lambda m: "Post-EO" if m >= EO_DATE else "Pre-EO"
    )

    bars = alt.Chart(monthly).mark_bar().encode(
        x=alt.X("yearmonth(month):T", title="Month"),
        y=alt.Y("pct_near:Q",
                title=f"% of proposed DCs within {radius_mi:g} mi of a Superfund site"),
        color=alt.Color("period:N", sort=["Pre-EO", "Post-EO"],
                        scale=scale_for(EO_COLORS),
                        legend=alt.Legend(orient="top-left", title=None)),
        tooltip=[
            alt.Tooltip("yearmonth(month):T", title="Month"),
            alt.Tooltip("pct_near:Q", title="% near", format=".1f"),
            alt.Tooltip("near_sf:Q", title="Near Superfund", format=","),
            alt.Tooltip("total:Q", title="Proposals that month", format=","),
        ],
    )

    st.altair_chart(
        (bars + eo_rule()).properties(
            width="container", height=340,
            title=(f"Monthly share of proposed data centers within {radius_mi:g} "
                   f"mile(s) of a Superfund site"),
        )
    )
    st.caption(f"Months with fewer than {min_proposals} proposals are omitted.")
