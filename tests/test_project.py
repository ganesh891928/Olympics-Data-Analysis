"""Run with:  pytest"""
import os
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import analysis  # noqa: E402
import ml  # noqa: E402
import preprocessor  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return preprocessor.preprocess()


def test_paris_medals_match_official_table(df):
    medals = analysis.event_medals(df[df["Year"] == 2024])
    rebuilt = medals.groupby("NOC").size()
    official = ml.official_medals()
    official = official[official["year"] == 2024].set_index("noc")["total"]
    assert rebuilt.to_dict() == official.to_dict()


def test_team_medal_counts_once(df):
    tally = analysis.medal_tally(analysis.event_medals(df), year=2024, country="USA")
    assert tally["Total"].sum() == 126


def test_athlete_history_uses_earlier_games_only(df):
    data = ml.athlete_table(df)
    first = df.groupby("ID")["Year"].min()
    debut = data[data["Year"] == data["ID"].map(first)]
    assert (debut["past_medals"] == 0).all()
    assert (debut["past_games"] == 0).all()


def test_first_games_has_no_country_record(df):
    data = ml.athlete_table(df)
    new_sport = data[(data["Sport"] == "Breaking") & (data["Year"] == 2024)]
    assert new_sport["country_sport_rate"].isna().all()


def run_page(script):
    app = AppTest.from_string(script, default_timeout=300).run()
    assert not app.exception, [e.value for e in app.exception]
    return app


@pytest.mark.parametrize("page", ["explore.home", "explore.medal_tally", "explore.trends",
                                  "explore.country", "explore.athletes", "predict.forecast",
                                  "predict.athlete"])
def test_page_renders(page):
    module, function = page.split(".")
    run_page(f"from views import {module}\n{module}.{function}()")


def test_every_country_and_sport(df):
    app = run_page("from views import explore\nexplore.country()")
    for name in ["Andorra", "Afghanistan", "USA"]:
        app.selectbox[0].set_value(name).run()
        assert not app.exception
    app = run_page("from views import predict\npredict.athlete()")
    for sport in app.selectbox[0].options:
        app.selectbox[0].set_value(sport).run()
        assert not app.exception, sport


def test_app_starts():
    app = AppTest.from_file(str(ROOT / "App.py"), default_timeout=300).run()
    assert not app.exception
