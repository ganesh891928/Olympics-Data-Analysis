"""Pages for the two machine-learning models."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import ml
import ui

NOT_COUNTRIES = ["Individual Neutral Athletes", "Refugee Olympic Team"]


def forecast():
    bundle = ui.load_models()["country"]
    model, scores, best = bundle["model"], bundle["scores"], bundle["best"]
    future = bundle["future"][~bundle["future"]["region"].isin(NOT_COUNTRIES)]
    ui.header("Medal forecast",
              "How many medals will each country win at Los Angeles 2028?")
    ranking, whatif, quality = st.tabs(["2028 forecast", "What-if simulator", "How accurate is it?"])

    with ranking:
        st.caption("Assumes each country sends the same squad as in 2024 (France, the 2024 host, "
                   "goes back to its 2020 size) and the USA hosts. Russia did not compete as a "
                   "team in 2024, so it is not listed.")
        out = future.sort_values("forecast", ascending=False)[["region", "prev_medals", "forecast"]]
        out.columns = ["Country", "2024 medals", "2028 forecast"]
        fig = px.bar(out.head(15).iloc[::-1], x="2028 forecast", y="Country", orientation="h",
                     text_auto=".0f", color_discrete_sequence=[ui.BLUE])
        fig.update_layout(yaxis_title=None, xaxis_title="Predicted medals")
        ui.chart(fig, 500)
        st.dataframe(out.round(1), hide_index=True, width="stretch")
        st.download_button("Download CSV", out.round(2).to_csv(index=False),
                           "medal_forecast_2028.csv", "text/csv")

    with whatif:
        countries = sorted(future["region"])
        name = st.selectbox("Country", countries, index=countries.index("India"))
        row = future[future["region"] == name].drop(columns="forecast").copy()
        squad = int(row["athletes"].iloc[0])
        athletes = st.slider("Athletes sent", 1, max(2 * squad, 100), squad, key=f"squad_{name}")
        host = st.checkbox("Country is the host", bool(row["is_host"].iloc[0]), key=f"host_{name}")
        row["athletes"], row["is_host"] = athletes, int(host)
        # a bigger squad normally enters proportionally more events
        row["events_entered"] = np.minimum(row["events_entered"] * athletes / squad,
                                           row["events_held"])
        predicted, previous = model.predict(row)[0], row["prev_medals"].iloc[0]
        left, right = st.columns(2)
        left.metric("2024 medals", f"{previous:.0f}", border=True)
        right.metric("Forecast", f"{predicted:.1f}", f"{predicted - previous:+.1f}", border=True)
        st.caption("This shows how the model responds to its inputs. It is a pattern in past "
                   "data, not proof that sending more athletes causes more medals.")

    with quality:
        base = scores.loc["Baseline (same as last Games)"]
        ui.metrics({"Chosen model": best,
                    "Average error": f"{scores.loc[best, 'Test MAE']:.2f} medals",
                    "Baseline error": f"{base['Test MAE']:.2f} medals"})
        st.write(f"Each Games is predicted using only earlier ones. The model is chosen on "
                 f"{ml.VALIDATION_YEARS} and scored on {ml.TEST_YEARS}. The baseline repeats "
                 "the last medal count.")
        st.dataframe(scores.round(3), width="stretch")
        year = st.radio("Test year", ml.TEST_YEARS, index=len(ml.TEST_YEARS) - 1, horizontal=True)
        result = bundle["backtest"][bundle["backtest"]["Year"] == year]
        fig = px.scatter(result, x="medals", y="predicted", hover_name="region",
                         color_discrete_sequence=[ui.BLUE],
                         labels={"medals": "Actual medals", "predicted": "Predicted medals"})
        fig.update_traces(marker={"size": 9})
        limit = result[["medals", "predicted"]].max().max()
        fig.add_shape(type="line", x0=0, y0=0, x1=limit, y1=limit,
                      line={"dash": "dash", "color": ui.GREY})
        ui.chart(fig)


def athlete():
    bundle = ui.load_models()["athlete"]
    latest, record, model = bundle["latest"], bundle["record"], bundle["model"]
    ui.header("Athlete medal predictor",
              "The chance of winning a medal in one event, from information known before the Games.")
    predict, quality = st.tabs(["Predict", "How accurate is it?"])

    with predict:
        inputs, result = st.columns([3, 2], gap="large")
        with inputs, st.container(border=True):
            left, right = st.columns(2)
            sports = sorted(latest["Sport"].unique())
            sport = left.selectbox("Sport", sports, index=sports.index("Athletics"))
            in_sport = latest[latest["Sport"] == sport]
            sex = right.radio("Sex", sorted(in_sport["Sex"].dropna().unique()), horizontal=True,
                              format_func={"F": "Women", "M": "Men"}.get)
            pool = in_sport[in_sport["Sex"] == sex]
            event = left.selectbox("Event", sorted(pool["Event"].unique(),
                                                   key=lambda e: ("Mixed" in e, e)))
            countries = bundle["countries"]
            country = right.selectbox("Country", countries, index=countries.index("India"))
            entrants = pool[pool["Event"] == event]
            ages = entrants["Age"].dropna()
            typical = int(ages.median() if len(ages) else pool["Age"].median())
            age = st.slider("Age", 12, 70, typical, key=f"age_{event}")
            past_games = left.number_input("Previous Olympics attended", 0, 8, 0)
            past_medals = right.number_input("Previous Olympic medals", 0, 30, 0,
                                             disabled=past_games == 0)
            is_host = st.toggle("Competing at home")

        known = (country, sport) in record.index
        rate, count = record.loc[(country, sport)] if known else (np.nan, 0)
        row = pd.DataFrame([{
            "Sex": sex, "Sport": sport, "Age": age, "is_host": int(is_host),
            "past_games": past_games, "past_medals": past_medals if past_games else 0,
            "country_sport_rate": rate,
            "team_size": int(round(entrants.groupby("region").size().median())),
            "competitors": len(entrants)}])
        probability = model.predict_proba(row[ml.ATHLETE_FEATURES])[0, 1]
        average = entrants["won"].mean()

        with result:
            st.metric("Chance of a medal", f"{probability:.1%}",
                      f"{(probability - average) * 100:+.1f} points vs average entrant",
                      border=True)
            st.progress(float(probability))
            st.metric("Average entrant in this event (2024)", f"{average:.1%}", border=True)
            if known:
                st.caption(f"{country} has {int(count):,} past entries in {sport}; "
                           f"{rate:.1%} won a medal.")
            else:
                st.caption(f"{country} has no past entries in {sport} in this data.")

    with quality:
        scores = bundle["scores"]
        chosen = scores.loc["Gradient boosting"]
        ui.metrics({"ROC AUC": f"{chosen['ROC AUC']:.2f}", "PR AUC": f"{chosen['PR AUC']:.2f}",
                    "Brier score": f"{chosen['Brier']:.3f}"})
        st.write(f"Trained on Games before {ml.TEST_YEARS[0]} and tested on {ml.TEST_YEARS}. "
                 "Higher AUC is better; lower Brier is better.")
        st.dataframe(scores.round(3), width="stretch")
        left, right = st.columns(2)
        with left:
            names = {"country_sport_rate": "Country's record in sport", "team_size": "Team size",
                     "competitors": "Competitors", "past_medals": "Past medals",
                     "past_games": "Past Games", "is_host": "Home advantage"}
            importance = bundle["importance"]
            fig = px.bar(x=importance.values, y=[names.get(i, i) for i in importance.index],
                         orientation="h", color_discrete_sequence=[ui.BLUE],
                         labels={"x": "Drop in ROC AUC when shuffled", "y": ""})
            ui.chart(fig, title="What drives the prediction")
        with right:
            fig = px.line(bundle["calibration"], x="Predicted", y="Actual", markers=True,
                          color_discrete_sequence=[ui.BLUE])
            fig.add_shape(type="line", x0=0, y0=0, x1=0.6, y1=0.6,
                          line={"dash": "dash", "color": ui.GREY})
            ui.chart(fig, title="Predicted vs actual")
