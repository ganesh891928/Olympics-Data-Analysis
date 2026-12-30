"""Streamlit pages for the two machine-learning models."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import ml


@st.cache_resource(show_spinner="Training and backtesting the country models…")
def country_bundle(_df):
    table = ml.country_table(_df, ml.official_medals())
    scores, best, backtest = ml.evaluate_country_models(table)
    return table, scores, best, backtest, ml.fit_country_model(table, best)


@st.cache_resource(show_spinner="Training the athlete models (about 30 seconds, first visit only)…")
def athlete_bundle(_df):
    data = ml.athlete_table(_df)
    scores, importance, calibration = ml.evaluate_athlete_models(data)
    return data, scores, importance, calibration, ml.fit_athlete_model(data)


def country_forecast_page(df):
    table, scores, best, backtest, model = country_bundle(df)
    st.title("Medal Forecast by Country")
    st.caption("How many medals will a country win at the next Games? "
               "Data covers Games up to Paris 2024, so the forecast is for Los Angeles 2028.")

    forecast_tab, whatif_tab, score_tab = st.tabs(
        ["2028 forecast", "What-if simulator", "How good is it?"])
    future = ml.next_games_features(table)
    future["forecast"] = model.predict(future)
    # neutral and refugee teams are not countries
    future = future[~future["region"].isin(["Individual Neutral Athletes", "Refugee Olympic Team"])]

    with forecast_tab:
        st.write("Scenario: each country sends the same squad as in 2024 (France, the 2024 host, "
                 "goes back to its 2020 squad size) and the USA is host. "
                 "Russia did not compete as a team in 2024, so it is not listed.")
        top = future.nlargest(20, "forecast")
        fig = px.bar(top.sort_values("forecast"), x="forecast", y="region",
                     orientation="h", height=600,
                     labels={"forecast": "Predicted medals", "region": ""})
        st.plotly_chart(fig, width="stretch")
        out = future.sort_values("forecast", ascending=False)[
            ["region", "prev_medals", "forecast"]]
        out.columns = ["Country", "Medals in last Games", "Forecast 2028"]
        st.dataframe(out.round(1), hide_index=True, width="stretch")
        st.download_button("Download forecast (CSV)", out.round(2).to_csv(index=False),
                           "medal_forecast_2028.csv", "text/csv")

    with whatif_tab:
        countries = future.sort_values("region")["region"].tolist()
        country = st.selectbox("Country", countries,
                               index=countries.index("India") if "India" in countries else 0)
        row = future[future["region"] == country].drop(columns="forecast").copy()
        squad = int(row["athletes"].iloc[0])
        athletes = st.slider("Athletes sent", 1, max(2 * squad, 100), squad,
                             key=f"squad_{country}")
        host = st.checkbox("Country is the host", bool(row["is_host"].iloc[0]),
                           key=f"host_{country}")
        row["athletes"], row["is_host"] = athletes, int(host)
        # a bigger squad normally enters proportionally more events
        row["events_entered"] = np.minimum(
            row["events_entered"] * athletes / squad, row["events_held"])
        predicted = model.predict(row)[0]
        previous = row["prev_medals"].iloc[0]
        c1, c2 = st.columns(2)
        c1.metric("Medals in last Games", f"{previous:.0f}")
        c2.metric("Forecast", f"{predicted:.1f}", f"{predicted - previous:+.1f}")
        st.caption("This shows how the model responds to its inputs. It is a pattern in "
                   "past data, not proof that sending more athletes causes more medals.")

    with score_tab:
        st.write(f"Each Games is predicted using only earlier Games. The model is chosen on "
                 f"{ml.VALIDATION_YEARS} and then scored on {ml.TEST_YEARS}. "
                 f"**Chosen model: {best}.**")
        st.dataframe(scores.round(3), width="stretch")
        st.info("Last Games' medal count is already a very strong predictor. Compare every "
                "model against that baseline, not only against R².")
        year = st.radio("Test year", ml.TEST_YEARS, index=len(ml.TEST_YEARS) - 1,
                        horizontal=True)
        result = backtest[backtest["Year"] == year]
        fig = px.scatter(result, x="medals", y="predicted", hover_name="region",
                         labels={"medals": "Actual medals", "predicted": "Predicted medals"})
        limit = result[["medals", "predicted"]].max().max()
        fig.add_shape(type="line", x0=0, y0=0, x1=limit, y1=limit, line={"dash": "dash"})
        st.plotly_chart(fig, width="stretch")


def athlete_predictor_page(df):
    data, scores, importance, calibration, model = athlete_bundle(df)
    st.title("Athlete Medal Probability")
    st.caption("Estimates the chance that an athlete wins a medal in one event, "
               "using information available before the Games.")

    predict_tab, score_tab = st.tabs(["Predict", "How good is it?"])

    with predict_tab:
        latest = data[data["Year"] == data["Year"].max()]
        c1, c2 = st.columns(2)
        with c1:
            sports = sorted(latest["Sport"].unique())
            sport = st.selectbox("Sport", sports, index=sports.index("Athletics"))
            sex = st.radio("Sex", sorted(latest[latest["Sport"] == sport]["Sex"].dropna().unique()),
                           horizontal=True)
            pool = latest[(latest["Sport"] == sport) & (latest["Sex"] == sex)]
            event = st.selectbox("Event", sorted(pool["Event"].unique(), key=lambda e: ("Mixed" in e, e)))
            countries = sorted(data["region"].unique())
            country = st.selectbox("Country", countries, index=countries.index("India"))
        entrants = pool[pool["Event"] == event]
        ages = entrants["Age"].dropna()
        typical_age = int(ages.median()) if len(ages) else int(pool["Age"].median())
        with c2:
            age = st.slider("Age", 12, 70, typical_age, key=f"age_{event}")
            past_games = st.number_input("Previous Olympics attended", 0, 8, 0)
            past_medals = st.number_input("Previous Olympic medals", 0, 30, 0,
                                          disabled=past_games == 0)
            is_host = st.checkbox("Competing at home")

        # country record in this sport, across every Games in the data
        record = data[(data["region"] == country) & (data["Sport"] == sport)]["won"]
        team_size = int(round(entrants.groupby("region").size().median()))
        row = pd.DataFrame([{
            "Sex": sex, "Sport": sport, "Age": age,
            "is_host": int(is_host), "past_games": past_games,
            "past_medals": past_medals if past_games else 0,
            "country_sport_rate": record.mean() if len(record) else np.nan,
            "team_size": team_size, "competitors": len(entrants)}])
        probability = model.predict_proba(row[ml.ATHLETE_FEATURES])[0, 1]
        average = entrants["won"].mean()

        m1, m2 = st.columns(2)
        m1.metric("Chance of a medal", f"{probability:.1%}")
        m2.metric("Average entrant in this event (2024)", f"{average:.1%}")
        st.progress(float(probability))
        if len(record):
            st.caption(f"{country} has {len(record):,} past entries in {sport}, "
                       f"{record.mean():.1%} of which won a medal.")
        else:
            st.caption(f"{country} has no past entries in {sport} in this data.")

    with score_tab:
        st.write(f"Trained on Games before {ml.TEST_YEARS[0]}, tested on {ml.TEST_YEARS}. "
                 "Higher ROC AUC and PR AUC are better; lower Brier is better.")
        st.dataframe(scores.round(3), width="stretch")
        st.subheader("What drives the prediction")
        names = {"country_sport_rate": "Country's record in the sport",
                 "team_size": "Team size in event", "competitors": "Number of competitors",
                 "past_medals": "Athlete's past medals", "past_games": "Past Games attended",
                 "is_host": "Home advantage"}
        fig = px.bar(x=importance.values, y=[names.get(i, i) for i in importance.index],
                     orientation="h",
                     labels={"x": "Drop in ROC AUC when shuffled", "y": ""})
        st.plotly_chart(fig, width="stretch")
        st.subheader("Are the probabilities trustworthy?")
        fig = px.line(calibration, x="Predicted", y="Actual", markers=True)
        fig.add_shape(type="line", x0=0, y0=0, x1=0.6, y1=0.6, line={"dash": "dash"})
        st.plotly_chart(fig, width="stretch")
        st.caption("Points near the dashed line mean that, for example, a 30% prediction "
                   "came true about 30% of the time.")
