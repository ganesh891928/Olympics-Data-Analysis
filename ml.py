"""Machine-learning layer for the Olympics app: features, backtests and forecasts.

Every feature uses only what is knowable before a Games starts (past results and
the entry list), and every score is measured on Games the model never saw.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# Summer Games hosts, spelled as in noc_regions.csv
HOSTS = {1956: "Australia", 1960: "Italy", 1964: "Japan", 1968: "Mexico",
         1972: "Germany", 1976: "Canada", 1980: "Russia", 1984: "USA",
         1988: "South Korea", 1992: "Spain", 1996: "USA", 2000: "Australia",
         2004: "Greece", 2008: "China", 2012: "UK", 2016: "Brazil",
         2020: "Japan", 2024: "France", 2028: "USA", 2032: "Australia"}

FIRST_TRAIN_YEAR = 1964
NEXT_GAMES = 2028
VALIDATION_YEARS = [2008, 2012, 2016]   # used to choose the model
TEST_YEARS = [2020, 2024]               # used only to report its score

# --------------------------------------------------------------------------
# Country medal forecast (regression)
# --------------------------------------------------------------------------
COUNTRY_FEATURES = ["prev_medals", "prev2_medals", "prev_gold", "athletes",
                    "prev_athletes", "events_entered", "sports", "female_share",
                    "is_host", "events_held"]


def country_table(df, official=None):
    """One row per country per Summer Games.

    `official` (year, noc, gold, total) replaces counts derived from athlete rows.
    """
    keys = ["region", "Year"]
    entries = df.groupby(keys).agg(events_entered=("Event", "nunique"),
                                   sports=("Sport", "nunique"))
    people = df.drop_duplicates(keys + ["ID"])
    entries["athletes"] = people.groupby(keys).size()
    entries["female_share"] = (people["Sex"] == "F").groupby(
        [people["region"], people["Year"]]).mean()

    # a team medal counts once, not once per team member
    medals = df.dropna(subset=["Medal"]).drop_duplicates(
        ["Year", "NOC", "Event", "Medal"])
    entries["medals"] = medals.groupby(keys).size()
    entries["gold"] = medals[medals["Medal"] == "Gold"].groupby(keys).size()
    if official is not None:
        regions = df.drop_duplicates(["Year", "NOC"]).set_index(["Year", "NOC"])["region"]
        rows = official.join(regions, on=["year", "noc"]).rename(columns={"year": "Year"})
        totals = rows.groupby(["region", "Year"])[["total", "gold"]].sum()
        covered = entries.index.get_level_values("Year").isin(official["year"])
        entries.loc[covered, "medals"] = totals["total"].reindex(entries.index[covered])
        entries.loc[covered, "gold"] = totals["gold"].reindex(entries.index[covered])
    table = entries.fillna({"medals": 0, "gold": 0}).reset_index()
    table = table.sort_values(keys).reset_index(drop=True)

    # "previous" = the country's last appearance, so boycotts do not read as zero
    past = table.groupby("region")
    table["prev_medals"] = past["medals"].shift(1)
    table["prev2_medals"] = past["medals"].shift(2)
    table["prev_gold"] = past["gold"].shift(1)
    table["prev_athletes"] = past["athletes"].shift(1)
    lags = ["prev_medals", "prev2_medals", "prev_gold", "prev_athletes"]
    table[lags] = table[lags].fillna(0)

    table["is_host"] = (table["region"] == table["Year"].map(HOSTS)).astype(int)
    table["events_held"] = table["Year"].map(df.groupby("Year")["Event"].nunique())
    return table


class ChangeModel:
    """Predicts the change from the previous Games, then adds it back."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, frame):
        self.estimator.fit(frame[COUNTRY_FEATURES],
                           frame["medals"] - frame["prev_medals"])
        return self

    def predict(self, frame):
        change = self.estimator.predict(frame[COUNTRY_FEATURES])
        return np.clip(frame["prev_medals"].to_numpy() + change, 0, None)


class LastGames:
    """Baseline: every country repeats its previous medal count."""

    def fit(self, frame):
        return self

    def predict(self, frame):
        return frame["prev_medals"].to_numpy()


def country_models():
    return {
        "Baseline (same as last Games)": LastGames(),
        "Ridge regression": ChangeModel(make_pipeline(StandardScaler(), Ridge(alpha=10))),
        "Random forest": ChangeModel(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.6,
            random_state=42, n_jobs=-1)),
    }


def _backtest(table, model, years):
    """Walk forward: to predict a Games, train only on earlier Games."""
    parts = []
    for year in years:
        train = table[(table["Year"] >= FIRST_TRAIN_YEAR) & (table["Year"] < year)]
        test = table[table["Year"] == year]
        parts.append(test.assign(predicted=model.fit(train).predict(test)))
    return pd.concat(parts)


def _regression_scores(result):
    y, p = result["medals"], result["predicted"]
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": np.sqrt(mean_squared_error(y, p)),
            "R²": r2_score(y, p)}


def official_medals():
    return pd.read_csv("data/official_medals_2020_2024.csv")


def evaluate_country_models(table):
    rows, test_results = [], {}
    for name, model in country_models().items():
        validation = _regression_scores(_backtest(table, model, VALIDATION_YEARS))
        test_results[name] = _backtest(table, model, TEST_YEARS)
        test = _regression_scores(test_results[name])
        rows.append({"Model": name, "Validation MAE": validation["MAE"],
                     **{f"Test {k}": v for k, v in test.items()}})
    scores = pd.DataFrame(rows).set_index("Model")
    best = scores["Validation MAE"].idxmin()
    return scores, best, test_results[best]


def fit_country_model(table, name):
    return country_models()[name].fit(table[table["Year"] >= FIRST_TRAIN_YEAR])


def next_games_features(table, year=NEXT_GAMES):
    """Scenario for the Games after the data ends: same squads as last time.

    A host's squad is unusually large, so the last host goes back to the squad it
    sent the time before.
    """
    last_year = table["Year"].max()
    last = table[table["Year"] == last_year].set_index("region")
    host = HOSTS.get(last_year)
    squad = ["athletes", "events_entered", "sports", "female_share"]
    scenario = last.copy()
    before = table[(table["region"] == host) & (table["Year"] < last_year)]
    if host in last.index and len(before):
        for column in squad:
            scenario.loc[host, column] = before.iloc[-1][column]
    scenario, last = scenario.reset_index(), last.reset_index()
    future = scenario.assign(
        Year=year, prev2_medals=last["prev_medals"], prev_medals=last["medals"],
        prev_gold=last["gold"], prev_athletes=last["athletes"],
        is_host=(last["region"] == HOSTS.get(year)).astype(int))
    return future.drop(columns=["medals", "gold"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Athlete medal probability (classification)
# --------------------------------------------------------------------------
NUMERIC = ["Age", "is_host", "past_games", "past_medals",
           "country_sport_rate", "team_size", "competitors"]
CATEGORICAL = ["Sex", "Sport"]
ATHLETE_FEATURES = NUMERIC + CATEGORICAL


def athlete_table(df):
    """One row per athlete per event, with history taken from earlier Games only."""
    # height and weight are left out: they are missing for most 2020 and 2024 rows
    data = df[["ID", "Year", "region", "Sport", "Event", "Sex", "Age", "Medal"]].copy()
    data["won"] = data["Medal"].notna().astype(int)

    # athlete history
    history = data.groupby(["ID", "Year"])["won"].sum().reset_index()
    by_athlete = history.groupby("ID")
    history["past_games"] = by_athlete.cumcount()
    history["past_medals"] = by_athlete["won"].cumsum() - history["won"]
    data = data.merge(history.drop(columns="won"), on=["ID", "Year"], how="left")

    # country's medal rate in this sport before this Games
    rate = data.groupby(["region", "Sport", "Year"])["won"].agg(["sum", "count"]).reset_index()
    past = rate.groupby(["region", "Sport"])[["sum", "count"]].cumsum() - rate[["sum", "count"]]
    rate["country_sport_rate"] = past["sum"] / past["count"].replace(0, np.nan)
    data = data.merge(rate.drop(columns=["sum", "count"]),
                      on=["region", "Sport", "Year"], how="left")

    data["team_size"] = data.groupby(["Year", "Event", "region"])["ID"].transform("size")
    data["competitors"] = data.groupby(["Year", "Event"])["ID"].transform("size")
    data["is_host"] = (data["region"] == data["Year"].map(HOSTS)).astype(int)
    return data[data["Year"] >= FIRST_TRAIN_YEAR].reset_index(drop=True)


def boosted_classifier():
    encode = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
          CATEGORICAL)], remainder="passthrough")
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=250, max_leaf_nodes=31, min_samples_leaf=200,
        l2_regularization=1.0, categorical_features=[0, 1],
        early_stopping=False, random_state=42)
    return make_pipeline(encode, model)


def logistic_classifier():
    encode = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return make_pipeline(encode, LogisticRegression(max_iter=1000))


def _class_scores(y, p):
    return {"ROC AUC": roc_auc_score(y, p),
            "PR AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p)}


def evaluate_athlete_models(data):
    train = data[data["Year"] < TEST_YEARS[0]]
    test = data[data["Year"].isin(TEST_YEARS)]
    y = test["won"]
    rows = [{"Model": "Baseline (overall medal rate)",
             **_class_scores(y, np.full(len(y), train["won"].mean()))}]
    for name, model in [("Logistic regression", logistic_classifier()),
                        ("Gradient boosting", boosted_classifier())]:
        model.fit(train[ATHLETE_FEATURES], train["won"])
        p = model.predict_proba(test[ATHLETE_FEATURES])[:, 1]
        rows.append({"Model": name, **_class_scores(y, p)})

    # explain the boosted model (the last one fitted) on unseen data
    sample = test.sample(min(8000, len(test)), random_state=42)
    result = permutation_importance(model, sample[ATHLETE_FEATURES], sample["won"],
                                    scoring="roc_auc", n_repeats=3, random_state=42)
    importance = pd.Series(result.importances_mean, index=ATHLETE_FEATURES).sort_values()

    bins = pd.qcut(p, 10, duplicates="drop")
    calibration = pd.DataFrame({"Predicted": p, "Actual": y.to_numpy()}).groupby(
        bins, observed=True).mean().reset_index(drop=True)
    return pd.DataFrame(rows).set_index("Model"), importance, calibration


def fit_athlete_model(data):
    return boosted_classifier().fit(data[ATHLETE_FEATURES], data["won"])
