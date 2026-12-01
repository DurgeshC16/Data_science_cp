"""Presentation chart defaults for dark, responsive Streamlit panels."""

import altair as alt
import streamlit as st

CYAN = "#6edee4"
EMERALD = "#50dfa2"
BLUE = "#569bfd"
AMBER = "#ffba79"
COLORS = [CYAN, BLUE, EMERALD, AMBER, "#aa99fc", "#f18091", "#86b1cf"]


def render_chart(chart: alt.TopLevelMixin) -> None:
    """Render the supplied Vega-Lite chart with the dashboard's offline palette."""
    st.altair_chart(
        chart.configure(background="transparent", font="Segoe UI")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#acbfd3",
            titleColor="#c9d9e9",
            gridColor="#253a51",
            domainColor="#365269",
            tickColor="#365269",
            labelFontSize=12,
        )
        .configure_legend(labelColor="#cae1ee", titleColor="#e2edf8")
        .configure_title(color="#dcebf7"),
        theme=None,
        use_container_width=True,
    )
