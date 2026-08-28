"""
viz.py
─────────────────────────────────────────────────────────────────────────────
Shared visual language for the "hero" charts — the ones that appear on the
narrative pages (Data Center and Superfund Sites - the Executive Order / The Executive Order / Regional Effects).

Hero charts are built with Altair and rendered via ``st.altair_chart`` so
they inherit the app theme from ``.streamlit/config.toml`` (font, the
``chart*Colors`` palettes) and render as crisp, reflowing vector.

This module adds the editorial polish Streamlit's default Vega theme does
not: left-anchored titles (matching the page's ``st.header``), a whisper
dotted grid, no view border, square legend swatches. Call
``configure_altair()`` once per page (next to ``define_plot_style()``); it
is idempotent.

Semantic colours mirror ``chartCategoricalColors`` in the config so
explicit encodings (pre/post EO, "the finding") stay consistent with the
auto-assigned series colours. The matplotlib components in
``src/tufte_style.py`` are themed independently — keep them in sync by eye.
─────────────────────────────────────────────────────────────────────────────
"""
import altair as alt
import pandas as pd

from constants import EO_DATE

# ── Semantic palette (mirror of .streamlit/config.toml) ──────
INK        = "#2A2724"   # text / marks
MOSS       = "#4A6C53"   # primary / neutral series
TERRACOTTA = "#B25E3F"   # "the finding" — the post-EO shift
OCHRE      = "#C89B3C"   # Superfund / contamination dimension
SLATE      = "#5E7E92"
PLUM       = "#8E7A9B"
STONE      = "#8C8378"
FOG        = "#B8B0A4"   # muted — inactive / background series
GRID       = "#E4DCCC"   # borderColor

PRE_EO  = SLATE
POST_EO = TERRACOTTA

# ── Series palettes for the hero charts ──────────────────────
# Earthy re-mapping of the legacy palettes in constants.py /
# src/tufte_style.py, so Altair components share one visual language.
# Convert a matplotlib component by swapping its palette import for the
# matching one here.

# Canonical five-value ``dashboard_status`` palette + display order.
STATUS_COLORS = {
    "Proposed":           MOSS,
    "Under Construction": OCHRE,
    "Operational":        SLATE,
    "Expanding":          PLUM,
    "Inactive":           FOG,
}

REGION_COLORS = {            # census_region
    "Northeast": PLUM,
    "South":     TERRACOTTA,
    "Midwest":   SLATE,
    "West":      MOSS,
}

EO_COLORS = {"Pre-EO": PRE_EO, "Post-EO": POST_EO}


def scale_for(mapping: dict) -> alt.Scale:
    """``alt.Scale`` with domain/range taken from an ordered colour dict."""
    return alt.Scale(domain=list(mapping), range=list(mapping.values()))


def eo_rule(label: str | None = "EO 14318"):
    """
    A dashed vertical rule at ``EO_DATE`` for layering onto any chart with a
    temporal ``x`` (field name ``x`` or a ``yearmonth`` transform of a date).
    Layer it last: ``(bars + eo_rule()).properties(...)``.
    """
    d = pd.DataFrame({"eo": [pd.Timestamp(EO_DATE)]})
    rule = alt.Chart(d).mark_rule(
        color=INK, strokeDash=[4, 3], size=1, opacity=0.65,
    ).encode(x="eo:T")
    if not label:
        return rule
    txt = alt.Chart(d).mark_text(
        text=label, align="left", dx=4, dy=6, baseline="top",
        fontSize=10, color=INK, opacity=0.85,
    ).encode(x="eo:T")
    return rule + txt

_THEME_NAME = "dc_superfund"
_configured = False


def _theme_spec() -> dict:
    """Editorial polish layered on top of Streamlit's injected Vega theme."""
    return {
        "config": {
            "background": None,
            "view": {"stroke": None},
            "axis": {
                "labelColor": INK,
                "titleColor": INK,
                "titleFontWeight": 500,
                "labelFontSize": 12,
                "titleFontSize": 12,
                "domainColor": GRID,
                "tickColor": GRID,
                "gridColor": GRID,
                "gridDash": [1, 3],
                "gridOpacity": 0.8,
            },
            "legend": {
                "labelColor": INK,
                "titleColor": INK,
                "titleFontWeight": 500,
                "labelFontSize": 12,
                "titleFontSize": 12,
                "symbolType": "square",
            },
            "title": {
                "color": INK,
                "fontSize": 15,
                "fontWeight": 600,
                "anchor": "start",
                "offset": 12,
            },
        }
    }


def configure_altair() -> None:
    """Register + enable the hero-chart Altair theme. Idempotent."""
    global _configured
    if _configured:
        return
    try:
        alt.theme.register(_THEME_NAME, enable=True)(_theme_spec)
    except Exception:
        alt.theme.enable(_THEME_NAME)
    _configured = True
