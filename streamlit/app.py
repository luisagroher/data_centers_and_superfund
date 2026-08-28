"""
app.py
─────────────────────────────────────────────────────────────────────────────
Streamlit entrypoint for the Data Centers × Superfund project.

This is the landing page. It carries the text-driven introduction / background
(EO 14318, what Superfund sites are, why build data centers there, the
transparency gap) and hands off to the analysis pages:

    pages/1_Map_Explorer.py    — interactive drill-down map
    pages/2_Data_Center_and_Superfund_Sites_-_the_Executive_Order.py       — scale + speed of the buildout, EO as inflection
    pages/3_The_Executive_Order.py   — did proposals shift toward contamination, and when
    pages/4_Regional_Effects.py  — regional / state / site concentration + responses

The developer component gallery that used to be the entrypoint now lives at
pages/5_Component_Gallery.py.

Source text: streamlit/landing.md

Run (from project root)
───────────────────────
    streamlit run streamlit/app.py
─────────────────────────────────────────────────────────────────────────────
"""
import sys
from pathlib import Path

# Make ``src`` importable when launched via ``streamlit run streamlit/app.py``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(
    page_title="AI, Data Centers, and Superfund Sites",
    layout="wide",
)

# ── Header ───────────────────────────────────────────────────
st.title("AI, Data Centers, and Superfund Sites")

st.markdown(
    "The United States has seen hundreds of data centers being proposed across "
    "the country to meet the tech industry's push for artificial intelligence "
    "(AI), all while the public grows increasingly concerned, especially "
    "regarding environmental and health impacts. The Trump administration has "
    "announced policies to make data center proposals more feasible, including "
    "making federally owned lands and resources available for large-scale data "
    "center development. This notably includes thousands of Superfund sites, "
    "which are contaminated sites where hazardous waste was dumped or "
    "improperly managed. These often have existing infrastructure that may be "
    "suitable for redevelopment, such as manufacturing facilities. Developing "
    "on these already environmentally sensitive sites with legacy contamination "
    "may cause further environmental and health risks, with little benefit to "
    "the communities who already live there."
)

st.markdown(
    "To help policymakers and community advocates better understand what the "
    "risks are, they must first understand *where* AI data centers are being "
    "proposed on Superfund sites. Our group produced a map and 2-page report to "
    "address this question."
)

# ── Navigation to the analysis pages ─────────────────────────
st.divider()
st.subheader("Explore the project")

st.page_link(
    "pages/1_Map_Explorer.py",
    label="**Map Explorer**",
    icon="🗺️",
)
st.caption(
    "Explore data centers and Superfund sites nationally, then drill into a "
    "state, city, or specific Superfund site."
)

st.markdown("**The story, in three parts:**")
story_a, story_b, story_c = st.columns(3)
with story_a:
    st.page_link("pages/2_Data_Center_and_Superfund_Sites_-_the_Executive_Order.py", label="**1 · Data Center and Superfund Sites - the Executive Order**", icon="📊")
    st.caption(
        "How big and how fast the AI data center buildout is, and the EO as "
        "the turning point."
    )
with story_b:
    st.page_link("pages/3_The_Executive_Order.py", label="**2 · The Executive Order**", icon="📈")
    st.caption(
        "Did proposals move closer to contaminated land after Executive Order "
        "14318 — and when?"
    )
with story_c:
    st.page_link("pages/4_Regional_Effects.py", label="**3 · Regional Effects**", icon="📍")
    st.caption(
        "Which regions, states, and specific Superfund sites the shift "
        "concentrates in."
    )

st.divider()

# ── In this report ───────────────────────────────────────────
st.markdown(
    """
**In this report**

- What are Superfund sites?
- Why are Superfund sites desirable locations for data centers?
- Why are data centers being proposed on Superfund sites a concern?
- Where does our map show AI data centers proposed on Superfund sites?
- What can be done to address these impacts?
"""
)

st.markdown(
    "Our group has compiled additional charts and analyses on our dashboard. A "
    "longer report can also be found here, which includes more in-depth "
    "information on the methodology, findings, and links to other advocacy "
    "resources."
)

# ── Background: Executive Order 14318 ────────────────────────
st.header("Background: Executive Order 14318")
st.markdown("*Accelerating Federal Permitting of Data Center Infrastructure*")
st.markdown(
    "As one of multiple orders of the Trump Administration's \"America's AI "
    "Action Plan\" to strengthen U.S. dominance in the global race for "
    "artificial intelligence (AI) (Georgia Recorder, 2025), President Donald "
    "Trump signed Executive Order 14318, *Accelerating Federal Permitting of "
    "Data Center Infrastructure*, which directed federal agencies to expedite "
    "permitting processes and make federally owned lands and resources "
    "available for large-scale data center development. Notably, this includes "
    "Superfund sites (White House, 2025)."
)

# ── What are Superfund sites? ────────────────────────────────
st.header("What are Superfund sites?")
st.markdown(
    "Superfund sites are the thousands of contaminated sites throughout the "
    "United States, where hazardous waste was dumped or improperly managed, "
    "such as manufacturing facilities, processing plants, landfills, and mining "
    "sites. After public attention to the health and environmental risks posed "
    "by these sites was brought to light in the late 1970s, the EPA was "
    "mandated to clean up the contamination, either by making responsible "
    "parties remediate the sites or reimbursing the government to clean up the "
    "sites (EPA, 2026)."
)

# ── Why are Superfund sites desirable locations for data centers? ──
st.header("Why are Superfund sites desirable locations for data centers?")
st.markdown(
    "The growing demand for data centers has led to interest in repurposing "
    "previously developed industrial land, including Superfund sites (McKinsey "
    "Report, 2025). Supporters argue that contaminated industrial properties "
    "may offer several advantages for data center development."
)
st.markdown(
    "The administration frames this as a \"win-win\", where existing structures "
    "can be converted at a lower cost and may garner support from communities "
    "and local governments to redevelop and revitalize the local economy. "
    "However, the prospect of locating AI infrastructure on contaminated land "
    "raises important questions about how expedited permitting for these "
    "projects may affect environmental justice, public health, and community "
    "participation — all of which we have seen arise for proposed data center "
    "projects across the nation. Those fighting against these rapid data center "
    "proposals also question the long-term impacts on local air quality, water "
    "resources and energy-system capacities."
)

# ── Why are data centers being proposed on Superfund sites a concern? ──
st.header("Why are data centers being proposed on Superfund sites a concern?")
st.markdown(
    "Despite a policy push to increase AI infrastructure on federal lands, "
    "there is surprisingly little public information about where data centers "
    "are being proposed relative to Superfund sites. Our approach seeks to "
    "address two main concerns regarding the lack of transparency: (1) "
    "Superfund sites are already an environmental justice concern (and building "
    "data centers may exacerbate this further) and (2) accelerated permitting "
    "may further ignore current climate laws and initiatives."
)

st.subheader("Data centers exacerbate environmental justice concerns")
st.markdown(
    "Proposals to build data centers disproportionately affect already "
    "overburdened areas, raising environmental justice concerns. Research from "
    "MIT has found that communities located near data centers are "
    "disproportionately communities of color and often experience "
    "higher-than-average levels of air pollution (Environmental Data and "
    "Governance Initiative, 2025). Similarly, the Kapor Foundation has "
    "documented a pattern in California in which data centers are frequently "
    "located in areas already burdened by environmental hazards. Data centers "
    "are often misportrayed as \"clean\" infrastructure, while being able to "
    "produce harmful air pollutants, including nitrogen oxides, and place "
    "significant demands on local energy and water systems (Pew Research, "
    "2025). These findings raise concerns that AI infrastructure may "
    "increasingly be concentrated in communities that already bear "
    "disproportionate environmental burdens. Emerging development trends "
    "suggest this concern extends beyond Superfund sites. For instance, "
    "developers looking to build data centers in or near active oil and gas "
    "fields may release more carbon dioxide and pollutants in an area that "
    "already suffers from poor air quality (Grist, 2026). While redevelopment "
    "may seemingly offer economic benefits (although research shows jobs "
    "created are temporary, construction jobs), construction activities can "
    "disturb previously contained, or legacy, contaminants, potentially "
    "creating new risks for workers and nearby residents."
)

st.subheader(
    "Accelerated permitting may further ignore current climate laws and "
    "initiatives"
)
st.markdown(
    "The Trump Administration has proposed several regulatory changes intended "
    "to accelerate construction of AI-related infrastructure. Already, we see "
    "that the EPA is proposing revisions to the Clean Air Act, so that owners "
    "or operators of data centers, manufacturing facilities, and energy "
    "projects can initiate construction on these non-emitting components prior "
    "to obtaining a preconstruction air permit (Holland & Hart, 2026). "
    "Traditionally, permitting processes provide regulators with time to assess "
    "environmental impacts and allow affected communities to review projects "
    "and submit comments before final decisions are made. Environmental and "
    "public health advocates worry that expedited permitting could weaken "
    "opportunities for environmental review and public participation. These "
    "concerns may be especially significant for projects proposed on or near "
    "contaminated sites, where environmental risks may already be elevated."
)
st.markdown(
    "Despite issuing guidelines for AI Center–Superfund site redevelopment, "
    "given the EPA's reduced role in upholding existing environmental "
    "regulations (EPA, 2026), these siting decisions may continue to "
    "disproportionately affect already overburdened areas, raising "
    "environmental justice concerns."
)

# ── Where on the map? ───────────────────────────────────────
st.header(
    "Where on the map are AI data centers being proposed on Superfund sites?"
)
st.markdown(
    "Our map shows that there are **657 proposed data centers** that are also "
    "located within 1 mile of a Superfund site."
)
st.markdown(
    "See the full national picture, and drill into any state, city, or site, in "
    "the **Map Explorer**. For the pre- vs. post-EO shift see **The Executive Order**, "
    "and for the regional and state breakdown see **Regional Effects**."
)
map_col, eo_col, land_col = st.columns(3)
with map_col:
    st.page_link("pages/1_Map_Explorer.py", label="Open Map Explorer", icon="🗺️")
with eo_col:
    st.page_link("pages/3_The_Executive_Order.py", label="Open The Executive Order", icon="📈")
with land_col:
    st.page_link("pages/4_Regional_Effects.py", label="Open Regional Effects", icon="📍")

# ── What can be done? ──────────────────────────────────────
st.header("What can be done to address these impacts?")
st.markdown(
    "**State-level moratoriums.** To ensure adequate time for a full review, a "
    "growing number of states and local governments are considering temporary "
    "pauses or moratoriums on certain data center projects to allow time for "
    "comprehensive review of environmental, water, energy, and land-use impacts "
    "before approving additional facilities. New York recently became the first "
    "state to pass a data center moratorium, which would ban any development of "
    "data centers. Texas also implemented a state-wide pause on approvals for "
    "new large-scale data center projects."
)
st.markdown(
    "At the local level, Dryden, NY has become the first town in New York to "
    "ban data centers and cryptomining (Ithaca Times, 2026). Monterey Park, "
    "California became the first city in the United States to vote to "
    "permanently ban data centers."
)
