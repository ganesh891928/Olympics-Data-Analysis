import pandas as pd


def preprocess():
    """Summer Games, 1896-2024, with a country (`region`) and medal flags."""
    df = pd.read_csv("athlete_events.csv")
    region_df = pd.read_csv("noc_regions.csv")

    df = df[df["Season"] == "Summer"]
    # Tokyo 2020 and Paris 2024, see build_data.py
    df = pd.concat([df, pd.read_csv("data/summer_2020_2024.csv")], ignore_index=True)
    df = df.merge(region_df[["NOC", "region"]], on="NOC", how="left")
    # A few NOC codes have no region (e.g. SGP); fall back to the team name
    df["region"] = df["region"].fillna(df["Team"])
    df = df.drop_duplicates().reset_index(drop=True)

    for medal in ["Gold", "Silver", "Bronze"]:
        df[medal] = (df["Medal"] == medal).astype(int)
    return df
