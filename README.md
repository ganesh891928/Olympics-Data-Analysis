# Olympics Data Analysis and Medal Prediction

Explore 128 years of Summer Olympics history (1896–2024) and predict medals with
machine learning.

**Live app:** https://olympics-data-analysis-qyrk3pp2fkzwin7jlb3v8h.streamlit.app/

## Features

| Page | What it answers |
|---|---|
| Medal Tally | Who won what, by year and country? |
| Overall Analysis | How have the Games grown? |
| Country wise Analysis | Where is a country strong? |
| Athlete wise Analysis | Age, height, weight and gender patterns |
| **Medal Forecast (ML)** | How many medals will each country win in 2028? With a what-if simulator |
| **Athlete Medal Predictor (ML)** | What is an athlete's chance of a medal in an event? |

## Method

- **No leakage:** every feature uses only past Games and the entry list.
- **Time-based testing:** models are tested on 2020 and 2024, which they never train on.
- **Baselines first:** each model is compared with a simple rule.

### 1. Country medal forecast (regression)

Features: previous two medal counts, previous gold, squad size, events and sports
entered, share of women, host flag and number of events held. Ridge regression and
random forest predict the *change* from the previous Games. The model is chosen by
walk-forward validation on 2008–2016.

| Model | Validation MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Baseline: same as last Games | 1.362 | 1.512 | 3.550 | 0.938 |
| Ridge regression | 1.406 | 1.446 | 2.987 | 0.956 |
| **Random forest** (chosen) | 1.310 | 1.341 | 3.039 | 0.955 |

On the unseen 2020 and 2024 Games the random forest's average error is about 11%
lower than the baseline's. The margin was much smaller on validation (about 4%),
and on 2012 and 2016 it did not beat the baseline on MAE, so treat the gain as modest.

### 2. Athlete medal probability (classification)

Features: sport, sex, age, host flag, past Games and medals, the
country's past medal rate in the sport, team size and number of competitors.

| Model | ROC AUC | PR AUC | Brier |
|---|---|---|---|
| Baseline: overall medal rate | 0.500 | 0.162 | 0.136 |
| Logistic regression | 0.797 | 0.438 | 0.113 |
| **Gradient boosting** | 0.816 | 0.475 | 0.108 |

Height and weight are not used: they are missing for most 2020 and 2024 rows.

The strongest signals are the country's record in the sport, team size and the
number of competitors. The predicted probabilities are close to the observed medal
rates (see the calibration chart in the app).

## Data

| Years | Source |
|---|---|
| 1896–2016 | `athlete_events.csv` ([rgriff23/Olympic_history](https://github.com/rgriff23/Olympic_history)) |
| 2020, 2024 entries | [moderndive/olympicAthletes](https://github.com/moderndive/olympicAthletes), Olympedia data, CC BY 4.0 |
| 2020 team medals | [KeithGalli/Olympics-Dataset](https://github.com/KeithGalli/Olympics-Dataset), MIT |
| 2024 medals | [Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) by Petro Ivaniuk, CC BY-NC-SA 4.0, downloaded from the copy in [simjoshi/Olympic_Data_Analysis](https://github.com/simjoshi/Olympic_Data_Analysis) |

`build_data.py` rebuilds `data/summer_2020_2024.csv` and checks it against the medal
table: Paris 2024 matches for all 1,044 medals; Tokyo 2020 has 1,074 of 1,080. The
country model uses the official table itself.

**Data licence:** `data/summer_2020_2024.csv` is shared under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so it is for
non-commercial use only. Full credits and the changes made are in
[data/LICENSE.md](data/LICENSE.md).

## Limitations

- The 2028 forecast assumes the same squads as 2024, except that France returns to its 2020 squad size.
- China's totals include Hong Kong, following the region mapping in `noc_regions.csv`. Russia did not compete as a team in 2024 and is not forecast.
- Athletes are matched across sources by name, sex and birth year, so some past records are missed.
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
build_data.py     Builds the 2020 and 2024 data
helper.py         Analysis queries
ml.py             Features, models and backtests
ml_pages.py       Prediction pages
evaluate.py       Prints model scores
```

## Tech stack

Python, pandas, scikit-learn, Streamlit, Plotly, Seaborn
