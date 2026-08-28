"""
regional_proximity_shift.py
─────────────────────────────────────────────────────────────────────────────
"Which regions shifted" table for "Regional Effects".

Share of data centers within a chosen distance (default 3 miles) of a
Superfund site, by census region, pre vs post EO, with the
percentage-point change. This is the geography behind the headline in
"The Executive Order" — the shift toward contamination is not spread evenly
across the country.

Distinct from ``eo_rate_by_region.py``: that shows proposals *per day*
(volume), this shows *proximity %* (composition).

Population: every data center with a ``census_region`` and a
``date_created`` (all five ``dashboard_status`` values). Small pre-EO
regional samples make some rows swingy, so each row's pre/post n are
shown.
─────────────────────────────────────────────────────────────────────────────
"""
import pandas as pd
import streamlit as st

from constants import EO_DATE, NEAR_SF_COL


def render(dc_gdf, radius_mi: float = 3, min_n: int = 10) -> None:
    """
    Render the pre/post-EO regional proximity-shift table.

    Parameters
    ----------
    dc_gdf : geopandas.GeoDataFrame
        Data center points. Must contain ``date_created``,
        ``census_region`` and the ``near_sf_*mi`` flag column for
        ``radius_mi``.
    radius_mi : float, default 3
        Distance threshold (one of ``NEAR_SF_COL``).
    min_n : int, default 10
        Regions with fewer than this many data centers on either side of
        the EO are flagged as small-sample in the table.

    Returns
    -------
    None
        Writes a table into the current Streamlit page.
    """
    near_col = NEAR_SF_COL[radius_mi]

    dc = dc_gdf.dropna(subset=["date_created", "census_region"])
    if dc.empty:
        st.info("No data centers with a region and creation date.")
        return

    is_post = dc["date_created"] >= EO_DATE

    rows = []
    for region, grp in dc.groupby("census_region"):
        g_pre = grp[~is_post.loc[grp.index]]
        g_post = grp[is_post.loc[grp.index]]
        pre_share = 100 * g_pre[near_col].mean() if len(g_pre) else float("nan")
        post_share = 100 * g_post[near_col].mean() if len(g_post) else float("nan")
        small = len(g_pre) < min_n or len(g_post) < min_n
        rows.append({
            "Region": region + (" *" if small else ""),
            "Pre-EO %": round(pre_share, 1),
            "Post-EO %": round(post_share, 1),
            "Change (pp)": round(post_share - pre_share, 1),
            "n pre": len(g_pre),
            "n post": len(g_post),
        })

    table = (
        pd.DataFrame(rows)
        .sort_values("Change (pp)", ascending=False, na_position="last")
        .set_index("Region")
    )

    dist_label = f"{radius_mi:g} mile{'s' if radius_mi != 1 else ''}"
    st.markdown(
        f"**Share of data centers within {dist_label} of a Superfund site — "
        f"by census region, pre vs post EO**"
    )
    st.dataframe(
        table.style.format({
            "Pre-EO %": "{:.1f}",
            "Post-EO %": "{:.1f}",
            "Change (pp)": "{:+.1f}",
        }),
        width="stretch",
    )
    st.caption(
        f"All data centers with a region and creation date. Rows marked * "
        f"have fewer than {min_n} on one side of the EO "
        f"({EO_DATE:%b %-d, %Y}) — read their change with caution."
    )
