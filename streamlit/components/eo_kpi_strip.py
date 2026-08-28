"""
eo_kpi_strip.py
─────────────────────────────────────────────────────────────────────────────
Headline KPI strip for "The Executive Order" — the one-glance summary of the
pre/post-EO shift toward contaminated land.

Four metrics, computed live from ``dc_gdf`` at a chosen distance threshold
(default 1 mile), over every data center with a ``date_created`` (all five
``dashboard_status`` values):

    1. Data centers within the threshold of a Superfund site
    2. …of those, how many were created after EO 14318
    3. …and how many before
    4. Post-EO rate near Superfund sites vs the pre-EO rate (per day,
       which corrects for the two windows being different lengths)

The rate multiplier is dynamic — it depends on the span of
``date_created`` in the data — so it is computed, not hard-coded.
─────────────────────────────────────────────────────────────────────────────
"""
import streamlit as st

from constants import EO_DATE, NEAR_SF_COL


def render(dc_gdf, radius_mi: float = 1) -> None:
    """
    Render the pre/post-EO headline KPI strip.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``date_created`` and the
        ``near_sf_*mi`` flag column for ``radius_mi``.
    radius_mi : float, default 1
        Distance threshold (one of ``NEAR_SF_COL``) that defines "near a
        Superfund site".

    Returns
    -------
    None
        Writes a row of ``st.metric`` widgets into the current page.
    """
    near_col = NEAR_SF_COL[radius_mi]

    dc = dc_gdf.dropna(subset=["date_created"])
    if dc.empty:
        st.info("No data centers with a creation date.")
        return

    near = dc[dc[near_col] == 1]
    n_total = len(near)
    n_post = int((near["date_created"] >= EO_DATE).sum())
    n_pre = int((near["date_created"] < EO_DATE).sum())

    # Rate correction: the pre-EO and post-EO observation windows are not
    # the same length, so compare data-centers-per-day rather than raw counts.
    span_start = dc["date_created"].min()
    span_end = dc["date_created"].max()
    pre_days = max((EO_DATE - span_start).days, 1)
    post_days = max((span_end - EO_DATE).days, 1)
    pre_rate = n_pre / pre_days
    post_rate = n_post / post_days

    if pre_rate > 0:
        multiplier = f"{post_rate / pre_rate:.1f}×"
        delta = f"{post_rate / pre_rate:.1f}× pre-EO rate"
    else:
        multiplier = "—"
        delta = "no pre-EO baseline"

    dist_label = f"{radius_mi:g} mile{'s' if radius_mi != 1 else ''}"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Data centers within {dist_label} of a Superfund site", f"{n_total:,}")
    c2.metric("Created after the EO", f"{n_post:,}")
    c3.metric("Created before the EO", f"{n_pre:,}")
    c4.metric(
        "Post-EO rate near Superfund sites",
        multiplier,
        delta=delta,
        delta_color="off",
    )

    st.caption(
        f"All data centers with a creation date. Rate compares {n_post} over "
        f"{post_days} post-EO days with {n_pre} over {pre_days} pre-EO days. "
        f"EO 14318 signed {EO_DATE:%b %-d, %Y}."
    )
