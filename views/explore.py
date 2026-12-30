"""Pages that describe what happened."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gaussian_kde

import analysis
import ui


def home():
    df, medals = ui.load_data(), ui.load_medals()
    ui.header("Olympics Analytics",
              "128 years of Summer Games: explore the history, then predict what comes next.")
    ui.metrics({"Summer Games": df["Year"].nunique(), "Countries": df["region"].nunique(),
                "Athletes": f"{df['ID'].nunique() / 1000:.1f}K", "Medals awarded": f"{len(medals):,}"})
    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.medal_bars(analysis.medal_tally(medals).head(10), "Most successful countries", 420)
    with right:
        models = ui.load_models()
        future = models["country"]["future"].nlargest(8, "forecast")
        st.subheader("Los Angeles 2028 forecast")
        st.dataframe(future[["region", "forecast"]], hide_index=True, width="stretch",
                     column_config={"region": "Country", "forecast": st.column_config.ProgressColumn(
                         "Predicted medals", format="%.0f", min_value=0,
                         max_value=float(future["forecast"].max()))})
        st.caption("Random forest on past Games. See **Medal forecast** for how accurate it is.")


def medal_tally():
    df, medals = ui.load_data(), ui.load_medals()
    ui.header("Medal tally", "Filter by Games and country.")
    left, right = st.columns(2)
    year = left.selectbox("Games", ["All"] + sorted(df["Year"].unique(), reverse=True))
    country = right.selectbox("Country", ["All"] + sorted(df["region"].unique()))
    year = None if year == "All" else year
    country = None if country == "All" else country
    table = analysis.medal_tally(medals, year, country)
    if table.empty:
        st.info("No medals for this selection.")
        return
    ui.metrics({name: f"{table[name].sum():,}" for name in analysis.MEDALS + ["Total"]})
    if "Country" in table and len(table) > 1:
        ui.medal_bars(table.head(10), "Top 10")
    elif "Year" in table:
        fig = px.bar(table, x="Year", y=analysis.MEDALS, color_discrete_map=ui.MEDAL_COLORS)
        fig.update_layout(yaxis_title="Medals")
        ui.chart(fig)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download CSV", table.to_csv(index=False), "medal_tally.csv", "text/csv")


def trends():
    df = ui.load_data()
    ui.header("Trends", "How the Summer Games have grown.")
    latest = df[df["Year"] == df["Year"].max()]
    ui.metrics({"Host cities": df["City"].nunique(), "Sports in 2024": latest["Sport"].nunique(),
                "Events in 2024": latest["Event"].nunique(),
                "Countries in 2024": latest["region"].nunique()})
    growth, sports, athletes = st.tabs(["Growth", "Events by sport", "Top athletes"])
    with growth:
        left, right = st.columns(2)
        with left:
            ui.line(analysis.per_games(df, "region"), "Year", "Count", "Participating countries")
            ui.line(analysis.per_games(df, "ID"), "Year", "Count", "Athletes")
        with right:
            ui.line(analysis.per_games(df, "Event"), "Year", "Count", "Events")
            ui.line(analysis.gender_by_games(df), "Year", ["Men", "Women"], "Men and women")
    with sports:
        events = df.drop_duplicates(["Year", "Sport", "Event"])
        ui.heatmap(pd.crosstab(events["Sport"], events["Year"]), "Number of events")
    with athletes:
        sport = st.selectbox("Sport", ["All sports"] + sorted(df["Sport"].unique()))
        table = analysis.top_athletes(df, sport=None if sport == "All sports" else sport)
        st.dataframe(table, hide_index=True, width="stretch")


def country():
    df, medals = ui.load_data(), ui.load_medals()
    ui.header("Country profile", "One country's record, sport by sport.")
    countries = sorted(df["region"].unique())
    name = st.selectbox("Country", countries, index=countries.index("India"))
    won = medals[medals["region"] == name]
    ui.metrics({"Games attended": df[df["region"] == name]["Year"].nunique(),
                "Gold": int(won["Gold"].sum()), "Total medals": len(won),
                "Best sport": won["Sport"].mode().iat[0] if len(won) else "None yet"})
    if won.empty:
        st.info(f"{name} has not won a medal yet.")
        return
    by_year = won.groupby("Year").size().reset_index(name="Medals")
    ui.line(by_year, "Year", "Medals", "Medals at each Games")
    ui.heatmap(pd.crosstab(won["Sport"], won["Year"]), "Medals by sport")
    st.subheader("Top athletes")
    st.dataframe(analysis.top_athletes(df, country=name, n=10), hide_index=True, width="stretch")


def athletes():
    df = ui.load_data()
    ui.header("Athletes", "Age and body measurements.")
    people = df.drop_duplicates(["ID", "Year"]).dropna(subset=["Age"])
    ages, by_sport, body = st.tabs(["Age", "Gold medal age by sport", "Height and weight"])
    with ages:
        fig = go.Figure()
        groups = {"All athletes": (people, ui.BLUE)}
        for medal, color in ui.MEDAL_COLORS.items():
            groups[medal] = (df[df["Medal"] == medal].dropna(subset=["Age"]), color)
        grid = list(range(10, 61))
        for label, (group, color) in groups.items():
            fig.add_scatter(x=grid, y=gaussian_kde(group["Age"])(grid), name=label,
                            mode="lines", line={"color": color, "width": 2})
        fig.update_layout(xaxis_title="Age", yaxis_title="Share of athletes", hovermode="x unified")
        ui.chart(fig)
    with by_sport:
        gold = df[df["Medal"] == "Gold"].dropna(subset=["Age"])
        top = gold[gold["Sport"].isin(gold["Sport"].value_counts().head(20).index)]
        order = top.groupby("Sport")["Age"].median().sort_values().index.tolist()
        fig = px.box(top, x="Age", y="Sport", category_orders={"Sport": order},
                     color_discrete_sequence=[ui.BLUE])
        fig.update_layout(yaxis_title=None)
        ui.chart(fig, 620)
    with body:
        sports = sorted(df["Sport"].unique())
        sport = st.selectbox("Sport", sports, index=sports.index("Athletics"))
        group = df[df["Sport"] == sport].drop_duplicates("ID").dropna(subset=["Height", "Weight"])
        if group.empty:
            st.info("No height and weight records for this sport.")
            return
        group = group.sample(min(2500, len(group)), random_state=1)
        group = group.assign(Result=group["Medal"].fillna("No medal"))
        fig = px.scatter(group, x="Weight", y="Height", color="Result", symbol="Sex",
                         hover_name="Name", color_discrete_map={**ui.MEDAL_COLORS, "No medal": ui.GREY},
                         category_orders={"Result": ["No medal", "Bronze", "Silver", "Gold"]})
        fig.update_traces(marker={"size": 8, "opacity": 0.75})
        fig.update_layout(xaxis_title="Weight (kg)", yaxis_title="Height (cm)")
        ui.chart(fig, 520)
        st.caption("Height and weight are missing for most athletes in 2020 and 2024.")
