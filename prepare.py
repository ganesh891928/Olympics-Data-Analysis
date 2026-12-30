"""Do the slow work once, so the app only has to load the results:  python prepare.py"""
import joblib
import numpy as np

import ml
import preprocessor

DATA = "artifacts/summer.parquet"
MODELS = "artifacts/models.joblib"


def build_models(df):
    table = ml.country_table(df, ml.official_medals())
    scores, best, backtest = ml.evaluate_country_models(table)
    future = ml.next_games_features(table)
    model = ml.fit_country_model(table, best)
    future["forecast"] = model.predict(future)
    country = {"scores": scores, "best": best, "backtest": backtest,
               "future": future, "model": model}

    data = ml.athlete_table(df)
    scores, importance, calibration = ml.evaluate_athlete_models(data)
    record = data.groupby(["region", "Sport"])["won"].agg(["mean", "size"])
    athlete = {"scores": scores, "importance": importance, "calibration": calibration,
               "model": ml.fit_athlete_model(data), "record": record,
               "latest": data[data["Year"] == data["Year"].max()].reset_index(drop=True),
               "countries": sorted(data["region"].unique())}
    return {"country": country, "athlete": athlete}


def main():
    df = preprocessor.preprocess()
    columns = ["ID", "Name", "Sex", "Age", "Height", "Weight", "NOC", "Year", "City",
               "Sport", "Event", "Medal", "region", "Gold", "Silver", "Bronze"]
    df[columns].to_parquet(DATA, index=False)
    joblib.dump(build_models(df), MODELS, compress=3)


if __name__ == "__main__":
    np.random.seed(42)
    main()
