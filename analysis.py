"""Queries behind the Explore pages. Plain pandas, no Streamlit, so it is testable."""
import pandas as pd

MEDALS = ["Gold", "Silver", "Bronze"]


def event_medals(df):
    """One row per medal awarded: a team medal counts once, not once per member."""
    return df.dropna(subset=["Medal"]).drop_duplicates(["Year", "NOC", "Event", "Medal"])


def medal_tally(medals, year=None, country=None):
    """Tally by country, or by Games when a country is chosen without a year."""
    if year is not None:
        medals = medals[medals["Year"] == year]
    if country is not None:
        medals = medals[medals["region"] == country]
    by = "Year" if country is not None and year is None else "region"
    table = medals.groupby(by)[MEDALS].sum()
    table["Total"] = table.sum(axis=1)
    if by == "region":
        table = table.sort_values(["Gold", "Silver", "Bronze"], ascending=False)
    return table.reset_index().rename(columns={"region": "Country"})


def per_games(df, column):
    """Number of distinct values of `column` at each Games."""
    return df.groupby("Year")[column].nunique().reset_index(name="Count")


def top_athletes(df, sport=None, country=None, n=15):
    won = df.dropna(subset=["Medal"])
    if sport:
        won = won[won["Sport"] == sport]
    if country:
        won = won[won["region"] == country]
    table = pd.crosstab([won["ID"], won["Name"], won["region"], won["Sport"]], won["Medal"])
    table = table.reindex(columns=MEDALS, fill_value=0)
    table["Total"] = table.sum(axis=1)
    table = table.sort_values(["Total", "Gold"], ascending=False).head(n).reset_index()
    return table.drop(columns="ID").rename(columns={"Name": "Athlete", "region": "Country"})


def gender_by_games(df):
    people = df.drop_duplicates(["Year", "ID"])
    table = pd.crosstab(people["Year"], people["Sex"]).reindex(columns=["M", "F"], fill_value=0)
    return table.rename(columns={"M": "Men", "F": "Women"}).reset_index()
