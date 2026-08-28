"""
eo_rate_by_region.py
─────────────────────────────────────────────────────────────────────────────
TS Component 3 + companion rate table — Pre vs post-EO proposal rate
(proposals per day) by census region, filtered to a user-selected distance
from a Superfund site and (optionally) a single dashboard status, with a
per-region multiplier annotation. The full rate table is rendered beneath
the chart.

The radius slider controls which ``near_sf_*mi`` flag column defines
"nearby" — ``"5+"`` is the complement of ``near_sf_5mi``.

Altair / ``st.altair_chart`` — inherits the app theme.
─────────────────────────────────────────────────────────────────────────────
"""
import altair as alt
import pandas as pd
import streamlit as st

from constants import DEFAULT_RADIUS_MI, DISTANCE_THRESHOLDS_MI, EO_DATE, NEAR_SF_COL
from viz import EO_COLORS, POST_EO, configure_altair, scale_for

ALL_STATUSES = "All"
_RADIUS_OPTIONS = [*DISTANCE_THRESHOLDS_MI, "5+"]
_STATUS_OPTIONS = [
    ALL_STATUSES, "Proposed", "Under Construction", "Operational",
    "Expanding", "Inactive",
]


def _near_sf_mask(dc, radius_mi):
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
    Render pre/post-EO proposal rates by census region, plus a rate table,
    filtered to a chosen distance from a Superfund site and (optionally) a
    single status.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``date_created``,
        ``dashboard_status``, ``census_region``, and the ``near_sf_*mi``
        flag columns.

    Returns
    -------
    None
        Writes the chart and table directly into the current Streamlit page.
    """
    configure_altair()

    radius_mi = st.select_slider(
        "Radius (miles)", options=_RADIUS_OPTIONS, value=DEFAULT_RADIUS_MI,
        key="eo_rate_by_region_radius",
    )
    status = st.radio(
        "Status", _STATUS_OPTIONS, horizontal=True,
        key="eo_rate_by_region_status",
    )

    dc = dc_gdf.dropna(subset=["date_created", "census_region"]).copy()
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

    pre_days = max((EO_DATE - dc["date_created"].min()).days, 1)
    post_days = max((dc["date_created"].max() - EO_DATE).days, 1)

    grp = dc.groupby("census_region")["date_created"]
    rates = pd.DataFrame({
        "Pre-EO Count": grp.apply(lambda s: int((s < EO_DATE).sum())),
        "Post-EO Count": grp.apply(lambda s: int((s >= EO_DATE).sum())),
    })
    rates["Pre-EO"] = rates["Pre-EO Count"] / pre_days
    rates["Post-EO"] = rates["Post-EO Count"] / post_days
    rates = rates.sort_values("Post-EO", ascending=False)

    long = (
        rates.reset_index()
        .melt(id_vars="census_region", value_vars=["Pre-EO", "Post-EO"],
              var_name="period", value_name="rate")
    )
    region_order = rates.index.tolist()

    x = alt.X("census_region:N", sort=region_order, title="Census region",
              axis=alt.Axis(labelAngle=0))
    bars = alt.Chart(long).mark_bar().encode(
        x=x,
        xOffset=alt.XOffset("period:N", sort=["Pre-EO", "Post-EO"]),
        y=alt.Y("rate:Q", title="Proposals per day"),
        color=alt.Color("period:N", sort=["Pre-EO", "Post-EO"],
                        scale=scale_for(EO_COLORS),
                        legend=alt.Legend(orient="top-right", title=None)),
        tooltip=[
            alt.Tooltip("census_region:N", title="Region"),
            alt.Tooltip("period:N", title="Period"),
            alt.Tooltip("rate:Q", title="Proposals/day", format=".3f"),
        ],
    )

    mult = rates.reset_index()[["census_region", "Pre-EO", "Post-EO"]].copy()
    mult["y"] = mult[["Pre-EO", "Post-EO"]].max(axis=1)
    mult["label"] = mult.apply(
        lambda r: f"{r['Post-EO'] / r['Pre-EO']:.1f}×" if r["Pre-EO"] > 0 else "",
        axis=1,
    )
    mult_labels = alt.Chart(mult).mark_text(
        dy=-8, fontSize=11, fontWeight="bold", color=POST_EO,
    ).encode(x=x, y="y:Q", text="label:N")

    phrase = _radius_phrase(radius_mi).lower()
    prefix = "Data center" if status == ALL_STATUSES else status
    st.altair_chart(
        (bars + mult_labels).properties(
            width="container", height=340,
            title=f"{prefix} proposal rate pre vs post EO by region, {phrase} a Superfund site",
        )
    )

    table = rates[["Pre-EO Count", "Post-EO Count", "Pre-EO", "Post-EO"]].rename(
        columns={"Pre-EO": "Pre-EO Rate/Day", "Post-EO": "Post-EO Rate/Day"}
    )
    table["Multiplier"] = (
        table["Post-EO Rate/Day"] / table["Pre-EO Rate/Day"]
    ).round(1)
    total_pre = int(table["Pre-EO Count"].sum())
    total_post = int(table["Post-EO Count"].sum())
    table.loc["Total"] = [
        total_pre, total_post, total_pre / pre_days, total_post / post_days,
        round((total_post / post_days) / (total_pre / pre_days), 1)
        if total_pre > 0 else float("nan"),
    ]
    table["Pre-EO Rate/Day"] = table["Pre-EO Rate/Day"].round(3)
    table["Post-EO Rate/Day"] = table["Post-EO Rate/Day"].round(3)

    st.subheader("Rate table")
    st.dataframe(table, width="stretch")
