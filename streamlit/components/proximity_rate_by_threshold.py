"""
proximity_rate_by_threshold.py
─────────────────────────────────────────────────────────────────────────────
"The rate shift" chart for "The Executive Order".

For each distance band (0.5 / 1 / 3 / 5 miles), the *share* of data
centers that fall within that distance of a Superfund site, split on the
EO date — a pair of bars (pre-EO, post-EO) per band, with the
percentage-point change called out above each pair.

This is the like-for-like comparison the raw counts in
``dc_near_sf_thresholds.py`` can't give you: post-EO totals are inflated
by overall growth, but a *percentage* is not.

Population: every data center with a ``date_created`` (all five
``dashboard_status`` values). Split on ``date_created`` vs ``EO_DATE``.
─────────────────────────────────────────────────────────────────────────────
"""
import altair as alt
import pandas as pd
import streamlit as st

from constants import DISTANCE_THRESHOLDS_MI, EO_DATE, NEAR_SF_COL
from viz import INK, POST_EO, PRE_EO, configure_altair


def render(dc_gdf) -> None:
    """
    Render pre/post-EO proximity *rates* across all distance thresholds.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``date_created`` and every
        ``near_sf_*mi`` flag column.

    Returns
    -------
    None
        Writes the chart directly into the current Streamlit page.
    """
    configure_altair()

    dc = dc_gdf.dropna(subset=["date_created"])
    if dc.empty:
        st.info("No data centers with a creation date.")
        return

    is_post = dc["date_created"] >= EO_DATE
    pre, post = dc[~is_post], dc[is_post]
    n_pre, n_post = len(pre), len(post)

    order = [f"{t:g} mi" for t in DISTANCE_THRESHOLDS_MI]
    periods = ["Pre-EO", "Post-EO"]

    long_rows, delta_rows = [], []
    for t in DISTANCE_THRESHOLDS_MI:
        col = NEAR_SF_COL[t]
        label = f"{t:g} mi"
        pre_share = 100 * pre[col].mean()
        post_share = 100 * post[col].mean()
        long_rows += [
            {"threshold": label, "period": "Pre-EO", "share": pre_share, "n": n_pre},
            {"threshold": label, "period": "Post-EO", "share": post_share, "n": n_post},
        ]
        delta_rows.append({
            "threshold": label,
            "y": max(pre_share, post_share),
            "label": f"{post_share - pre_share:+.1f} pp",
        })

    df = pd.DataFrame(long_rows)
    deltas = pd.DataFrame(delta_rows)

    x = alt.X("threshold:N", sort=order, title="Distance to nearest Superfund site",
              axis=alt.Axis(labelAngle=0))
    x_offset = alt.XOffset("period:N", sort=periods)
    color = alt.Color(
        "period:N", sort=periods,
        scale=alt.Scale(domain=periods, range=[PRE_EO, POST_EO]),
        legend=alt.Legend(title=None, orient="top-left"),
    )

    bars = alt.Chart(df).mark_bar().encode(
        x=x,
        xOffset=x_offset,
        y=alt.Y("share:Q", title="% of data centers", scale=alt.Scale(domainMin=0)),
        color=color,
        tooltip=[
            alt.Tooltip("threshold:N", title="Threshold"),
            alt.Tooltip("period:N", title="Period"),
            alt.Tooltip("share:Q", title="Share", format=".1f"),
            alt.Tooltip("n:Q", title="n data centers", format=","),
        ],
    )

    bar_labels = alt.Chart(df).mark_text(dy=-4, fontSize=10, color=INK).encode(
        x=x, xOffset=x_offset, y=alt.Y("share:Q"),
        text=alt.Text("share:Q", format=".1f"),
    )

    delta_labels = alt.Chart(deltas).mark_text(
        dy=-18, fontSize=11, fontWeight="bold", color=POST_EO,
    ).encode(x=x, y=alt.Y("y:Q"), text="label:N")

    chart = (bars + bar_labels + delta_labels).properties(
        width="container",
        height=320,
        title="Share of data centers near a Superfund site, pre vs post EO 14318",
    )

    st.altair_chart(chart)

    st.caption(
        f"All data centers with a creation date (n = {n_pre:,} pre-EO, "
        f"{n_post:,} post-EO). Split on the EO date ({EO_DATE:%b %-d, %Y}); "
        f"\"pp\" is the change in percentage points."
    )
