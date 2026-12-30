"""Print the backtest scores quoted in the README:  python evaluate.py"""
import ml
import preprocessor

df = preprocessor.preprocess()

table = ml.country_table(df, ml.official_medals())
scores, best, _ = ml.evaluate_country_models(table)
print("Country medal forecast, test Games", ml.TEST_YEARS)
print(scores.round(3).to_string())
print("Chosen on validation:", best)

athletes = ml.athlete_table(df)
scores, importance, calibration = ml.evaluate_athlete_models(athletes)
print("\nAthlete medal classifier, test Games", ml.TEST_YEARS, f"({len(athletes):,} rows)")
print(scores.round(3).to_string())
print("\nPermutation importance (drop in ROC AUC)")
print(importance.sort_values(ascending=False).round(4).to_string())
print("\nCalibration by decile")
print(calibration.round(3).to_string(index=False))
