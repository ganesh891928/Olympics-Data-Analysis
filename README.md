# Olympics Data Analysis and Medal Prediction

Explore 120 years of Summer Olympics history (1896–2016) and predict medals with
machine learning.

**Live app:** https://olympics-data-analysis-qyrk3pp2fkzwin7jlb3v8h.streamlit.app/

## Features

| Page | What it answers |
|---|---|
| Medal Tally | Who won what, by year and country? |
| Overall Analysis | How have the Games grown? |
| Country wise Analysis | Where is a country strong? |
| Athlete wise Analysis | Age, height, weight and gender patterns |
| **Medal Forecast (ML)** | How many medals will each country win in 2020? With a what-if simulator |
| **Athlete Medal Predictor (ML)** | What is an athlete's chance of a medal in an event? |

## Method

- **No leakage:** every feature uses only past Games and the entry list.
- **Time-based testing:** models are tested on 2012 and 2016, which they never train on.
- **Baselines first:** each model is compared with a simple rule.

### 1. Country medal forecast (regression)

Features: previous two medal counts, previous gold, squad size, events and sports
entered, share of women, host flag and number of events held. Ridge regression and
random forest predict the *change* from the previous Games. The model is chosen by
walk-forward validation on 2000–2008.

| Model | Validation MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Baseline: same as last Games | 1.286 | 1.276 | 3.044 | 0.947 |
| Ridge regression | 1.495 | 1.377 | 3.103 | 0.945 |
| **Random forest** (chosen) | 1.224 | 1.308 | 2.965 | 0.950 |

**Honest reading:** the random forest only roughly matches the baseline. It has a
slightly worse MAE and a slightly better RMSE on the test Games. The last medal
count already explains most of the result, so the high R² is not evidence of a
strong model on its own.

### 2. Athlete medal probability (classification)

Features: sport, sex, age, height, weight, host flag, past Games and medals, the
country's past medal rate in the sport, team size and number of competitors.

| Model | ROC AUC | PR AUC | Brier |
|---|---|---|---|
| Baseline: overall medal rate | 0.500 | 0.149 | 0.127 |
| Logistic regression | 0.807 | 0.436 | 0.105 |
| **Gradient boosting** | 0.820 | 0.477 | 0.101 |

The strongest signals are the country's record in the sport, team size and the
number of competitors. The predicted probabilities are close to the observed medal
rates (see the calibration chart in the app).

## Limitations

- The data ends in 2016, so the 2020 forecast assumes the same squads as 2016.
- Injuries, current form, funding and qualification results are not in the data.
- Team sports appear as one row per athlete, so large teams weigh more in the athlete model.
- The what-if simulator shows model behaviour, not cause and effect.

## Run locally

```bash
pip install -r requirements.txt
streamlit run App.py
python evaluate.py   # reproduce the scores above
```

## Project structure

```
App.py            Streamlit app
preprocessor.py   Data cleaning
helper.py         Analysis queries
ml.py             Features, models and backtests
ml_pages.py       Prediction pages
evaluate.py       Prints model scores
```

## Tech stack

Python, pandas, scikit-learn, Streamlit, Plotly, Seaborn
