import pandas as pd

df = pd.read_csv('athlete_events.csv')
region_df = pd.read_csv('noc_regions.csv')
# Tokyo 2020 and Paris 2024, see build_data.py
recent_df = pd.read_csv('data/summer_2020_2024.csv')

def preprocess():
    global df, region_df

    # Keep only Summer Olympics data
    df = df[df['Season'] == "Summer"]
    df = pd.concat([df, recent_df], ignore_index=True)

    # Drop overlapping columns in region_df (except for 'NOC' which is used to merge)
    region_df = region_df.drop(columns=[col for col in ['region', 'notes'] if col in df.columns], errors='ignore')

    # Merge safely
    df = df.merge(region_df, on="NOC", how="left")

    # A few NOC codes have no region (e.g. SGP); fall back to the team name
    df["region"] = df["region"].fillna(df["Team"])

    # Drop duplicate rows if any
    df.drop_duplicates(inplace=True)

    # Create medal indicator columns
    df['Gold'] = (df['Medal'] == 'Gold').astype(int)
    df['Silver'] = (df['Medal'] == 'Silver').astype(int)
    df['Bronze'] = (df['Medal'] == 'Bronze').astype(int)

    return df
