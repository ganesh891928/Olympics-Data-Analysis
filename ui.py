"""Shared look: data loading, page headers and Plotly styling."""
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

import analysis
import prepare

BLUE, ORANGE, GREY = "#338ced", "#e76624", "#5f6368"
MEDAL_COLORS = {"Gold": "#d9a520", "Silver": "#aeb8c2", "Bronze": "#b86b35"}


@st.cache_data(show_spinner="Loading data…")
def load_data():
    return pd.read_parquet(prepare.DATA)


@st.cache_data
def load_medals():
    return analysis.event_medals(load_data())


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    try:
        return joblib.load(prepare.MODELS)
    except Exception:  # saved with other library versions: train again
        import preprocessor
        return prepare.build_models(preprocessor.preprocess())


def header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def metrics(values):
    """A row of bordered stat tiles from {label: value}."""
    for column, (label, value) in zip(st.columns(len(values)), values.items()):
        column.metric(label, value, border=True)


def chart(fig, height=420, title=None):
    if title:
        st.markdown(f"##### {title}")
    fig.update_layout(
        height=height, title_text="", margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "title": None},
        font={"color": "#efefef"}, hoverlabel={"bgcolor": "#191919"})
    fig.update_xaxes(gridcolor="#2a2a2a", zeroline=False)
    fig.update_yaxes(gridcolor="#2a2a2a", zeroline=False, automargin=True)
    fig.update_xaxes(automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def line(frame, x, y, title=None, height=360, **kwargs):
    fig = px.line(frame, x=x, y=y, markers=True, color_discrete_sequence=[BLUE, ORANGE], **kwargs)
    fig.update_traces(line={"width": 2}, marker={"size": 7})
    fig.update_layout(hovermode="x unified", xaxis_title=None)
    chart(fig, height, title)


def medal_bars(table, title=None, height=480):
    """Horizontal stacked Gold/Silver/Bronze bars, best country on top."""
    fig = px.bar(table.iloc[::-1], x=list(MEDAL_COLORS), y="Country", orientation="h",
                 color_discrete_map=MEDAL_COLORS)
    fig.update_traces(marker_line={"width": 1, "color": "#0f1012"})
    fig.update_layout(xaxis_title="Medals", yaxis_title=None)
    chart(fig, height, title)


def heatmap(pivot, title=None):
    fig = px.imshow(pivot, aspect="auto", labels={"x": "Games", "y": "", "color": "Count"},
                    color_continuous_scale=["#191919", "#0e3d7e", "#1b64be", "#338ced", "#cce3fd"])
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(showgrid=False)
    chart(fig, max(320, 20 * len(pivot) + 80), title)
