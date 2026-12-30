"""Build data/summer_2020_2024.csv:  python build_data.py <download_folder>

The base entry list is Olympedia data (moderndive/olympicAthletes, CC BY 4.0).
That file has no country and no medal on team and relay entries for 2020 and 2024,
so both are restored from two other sources and checked against the medal table:
  * Tokyo 2020: KeithGalli/Olympics-Dataset (MIT)
  * Paris 2024: official results as mirrored from the Kaggle "Paris 2024" dataset
Missing files are downloaded into <download_folder>.
"""
import re
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

GITHUB = "https://raw.githubusercontent.com/"
SOURCES = {
    "athlete_events_through_2026.csv": "moderndive/olympicAthletes/main/data-raw/athlete_events_through_2026.csv",
    "medal_table_summary.csv": "moderndive/olympicAthletes/main/data-raw/medal_table_summary.csv",
    "results.csv": "KeithGalli/Olympics-Dataset/master/clean-data/results.csv",
    "bios.csv": "KeithGalli/Olympics-Dataset/master/clean-data/bios.csv",
    "athletes.csv": "simjoshi/Olympic_Data_Analysis/HEAD/athletes.csv",
    "medallists.csv": "simjoshi/Olympic_Data_Analysis/HEAD/medallists.csv",
}
COLUMNS = ["ID", "Name", "Sex", "Age", "Height", "Weight", "Team", "NOC", "Games",
           "Year", "Season", "City", "Sport", "Event", "Medal"]


def tokens(name):
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    text = re.sub(r'\(.*?\)|"', " ", text.lower().replace("-", " "))
    return frozenset(re.findall(r"[a-z]+", text))


def same_person(a, b):
    """Name orders and middle names differ between sources."""
    return a == b or (len(a & b) >= 2 and (a <= b or b <= a))


SPORT_NAMES = {"3x3 Basketball": "Basketball", "Canoe Sprint": "Canoeing",
               "Artistic Swimming": "Synchronized Swimming"}


def quoted(text):
    """The strings inside a printed Python list such as ['a', "b's"]."""
    return [a or b for a, b in re.findall(r"'([^']*)'|\"([^\"]*)\"", str(text))]


def reference_2020(folder):
    r = pd.read_csv(folder / "results.csv")
    r = r[(r["year"] == 2020) & (r["type"] == "Summer")]
    event = r["event"].str.replace(" (Olympic)", "", regex=False)
    born = pd.read_csv(folder / "bios.csv").set_index("athlete_id")["born_date"]
    return pd.DataFrame({"name": r["as"], "noc": r["noc"], "event": r["discipline"] + "|" + event,
                         "medal": r["medal"], "born": r["athlete_id"].map(born), "sex": None})


def reference_2024(folder):
    athletes = pd.read_csv(folder / "athletes.csv")
    medallists = pd.read_csv(folder / "medallists.csv")
    entries = []
    for row in athletes.itertuples():
        disciplines = quoted(row.disciplines)
        for event in quoted(row.events) if disciplines else []:
            entries.append((row.name, row.country_code, f"{disciplines[0]}|{event}", None,
                            row.birth_date, row.gender[0]))
    medals = medallists.assign(event=medallists["discipline"] + "|" + medallists["event"],
                               medal=medallists["medal_type"].str.split().str[0])
    medals = medals.assign(sex=medals["gender"].str[0].replace("W", "F"))
    medals = medals[["name", "country_code", "event", "medal", "birth_date", "sex"]]
    medals.columns = entries_columns = ["name", "noc", "event", "medal", "born", "sex"]
    return pd.concat([pd.DataFrame(entries, columns=entries_columns), medals], ignore_index=True)


def gender(event):
    words = set(re.findall(r"[a-z]+", event.lower()))
    return "F" if words & {"women", "womens"} else "M" if words & {"men", "mens"} else "X"


def map_events(base, ref):
    """Match each reference event to the base event that shares the most athletes."""
    by_name = defaultdict(set)
    for name, noc, event in zip(base["Name"], base["NOC"], base["Event"]):
        by_name[(tokens(name), noc)].add(event)
    votes, size = defaultdict(Counter), Counter()
    for name, noc, event in ref[["name", "noc", "event"]].drop_duplicates().itertuples(index=False):
        size[event] += 1
        votes[event].update(by_name.get((tokens(name), noc), ()))
    base_size = base.groupby("Event")["Name"].nunique()
    scored = []
    for event, counts in votes.items():
        words = tokens(event.replace("|", " "))
        for target, shared in counts.items():
            if gender(event) not in ("X", gender(target)):
                continue
            overlap = shared / (size[event] + base_size[target] - shared)
            similarity = len(words & tokens(target)) / len(words | tokens(target))
            scored.append((overlap + 0.3 * similarity, event, target))
    mapping, used = {}, set()
    for _, event, target in sorted(scored, reverse=True):
        if event not in mapping and target not in used:
            mapping[event] = target
            used.add(target)
    return mapping


def repair(base, ref, year):
    base = base.reset_index(drop=True)
    # 1. country: from the athlete's other rows, then from the reference by name
    base["NOC"] = base["NOC"].fillna(base.groupby("ID")["NOC"].transform("first"))
    known = {}
    for name, noc in ref[["name", "noc"]].drop_duplicates().itertuples(index=False):
        known.setdefault(tokens(name), set()).add(noc)
    for i in base.index[base["NOC"].isna()]:
        key = tokens(base.at[i, "Name"])
        found = known.get(key) or set().union(*[v for k, v in known.items() if same_person(k, key)], set())
        if len(found) == 1:
            base.at[i, "NOC"] = next(iter(found))

    # 2. medals: the base medals are incomplete, so take them from the reference
    mapping = map_events(base, ref)
    for sex in ["Men", "Women"]:  # same race, different name
        mapping[f"Swimming (Aquatics)|10 kilometres Open Water, {sex}"] = f"Marathon Swimming 10 kilometres, {sex}"
    original = base["Medal"].copy()
    base["Medal"] = None
    groups = {key: list(index) for key, index in base.groupby(["Event", "NOC"]).groups.items()}
    medals = ref.dropna(subset=["medal"]).drop_duplicates(["name", "noc", "event"])
    added, unmapped = [], []

    def new_row(entry, template, event, medal):
        born = pd.to_datetime(entry.born, errors="coerce")
        sex = entry.sex if entry.sex in ("F", "M") else gender(entry.event)
        return {**template, "Event": event, "ID": None, "Name": entry.name, "NOC": entry.noc,
                "Sex": sex if sex in ("F", "M") else None, "Height": None, "Weight": None,
                "Age": year - born.year if pd.notna(born) else None, "Medal": medal}

    for m in medals.itertuples(index=False):
        event = mapping.get(m.event)
        if event is None:
            unmapped.append(m)
            continue
        key = tokens(m.name)
        rows = [i for i in groups.get((event, m.noc), []) if same_person(tokens(base.at[i, "Name"]), key)]
        if rows:
            base.loc[rows, "Medal"] = m.medal
        else:
            added.append(new_row(m, base[base["Event"] == event].iloc[0].to_dict(), event, m.medal))

    # events the base file lacks altogether: add every entrant, not only the medallists
    won = {(tokens(n), c, md) for n, c, md in zip(base["Name"], base["NOC"], base["Medal"])}
    missing = defaultdict(list)
    for m in unmapped:
        missing[m.event].append(m)
    new_events = []
    for event, winners in sorted(missing.items()):
        if sum((tokens(m.name), m.noc, m.medal) in won for m in winners) * 2 >= len(winners):
            continue  # the same event listed twice under another name
        discipline, label = event.split("|")
        discipline = re.sub(r" \(.*\)$", "", discipline)
        sport = SPORT_NAMES.get(discipline, discipline)
        if sport not in set(base["Sport"]):
            sport = next((s for s in base["Sport"].unique() if s in discipline), sport)
        if label in ("Men", "Women"):
            label = f"{discipline}, {label}"
        label = label if "," in label else re.sub(r"^(Men's|Women's) (.*)$", r"\2, \1", label)
        label = label.replace(", Men's", ", Men").replace(", Women's", ", Women")
        name = old_style(f"{sport} {label}", sport)
        template = {**base.iloc[0].to_dict(), "Sport": sport}
        medal_of = {(tokens(m.name), m.noc): m.medal for m in winners}
        entrants = ref[ref["event"] == event].drop_duplicates(["name", "noc"], keep="last")
        for entry in entrants.itertuples(index=False):
            added.append(new_row(entry, template, name, medal_of.get((tokens(entry.name), entry.noc))))
        new_events.append(name)
    print(f"{year}: events mapped {len(mapping)}, events added {new_events}, rows added {len(added)}, "
          f"rows dropped without country {int(base['NOC'].isna().sum())}")
    base = base[base["NOC"].notna()].copy()

    # keep a base medal only where the reference has nothing for that event and colour
    covered = set(zip(base.loc[base["Medal"].notna(), "Event"], base.loc[base["Medal"].notna(), "Medal"]))
    covered |= {(a["Event"], a["Medal"]) for a in added}
    original = original.loc[base.index]
    for i in base.index[original.notna()]:
        if (base.at[i, "Event"], original[i]) not in covered:
            base.at[i, "Medal"] = original[i]
    return pd.concat([base, pd.DataFrame(added)], ignore_index=True)


def old_style(event, sport):
    """'Athletics 100 metres, Men' -> "Athletics Men's 100 metres", as in earlier years."""
    match = re.match(r"(.*), (Men|Women|Mixed|Open)$", event)
    if not match:
        return event
    body, sex = match.groups()
    prefix = next((p for p in (f"Artistic {sport}", f"Rhythmic {sport}", "Beach Volleyball", sport)
                   if body == p or body.startswith(p + " ")), None)
    rest = body if prefix is None else body[len(prefix):].strip() or prefix
    label = {"Men": "Men's", "Women": "Women's"}.get(sex, "Mixed")
    return f"{sport} {label} {rest}"


def link_athletes(new, old):
    """Give returning athletes the ID they already have, so their history counts.

    A match needs the same sex, a birth year within one, and compatible names.
    """
    suffixes = {"jr", "sr", "ii", "iii", "iv"}

    def spellings(name):
        # athlete_events.csv drops accented letters ("Ins" for "Inès"), so try both
        dropped = str(name).encode("ascii", "ignore").decode()
        return {tokens(name) - suffixes, tokens(dropped) - suffixes}

    people = old.dropna(subset=["Age"]).drop_duplicates(["ID", "Year"])
    index = defaultdict(set)
    for row in people.itertuples():
        for name in spellings(row.Name):
            for word in name:
                index[(word, row.Sex, int(row.Year - row.Age))].add((name, row.ID))

    ids, fresh, next_id = {}, [], int(old["ID"].max()) + 1
    for row in new.itertuples():
        names = spellings(row.Name)
        born = int(row.Year - row.Age) if pd.notna(row.Age) else None
        person = (tokens(row.Name), row.Sex, born)
        if person not in ids:
            found = {(other, i) for name in names for word in name
                     for year in ([born - 1, born, born + 1] if born else [])
                     for other, i in index.get((word, row.Sex, year), ())}
            matches = {i for other, i in found if other in names} or {
                i for other, i in found if any(same_person(other, name) for name in names)}
            if len(matches) == 1:
                ids[person] = matches.pop()
            else:
                ids[person], next_id = next_id, next_id + 1
        fresh.append(ids[person])
    new = new.assign(ID=fresh)
    new["Sex"] = new["Sex"].fillna(new.groupby("ID")["Sex"].transform("first"))
    return new


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in SOURCES.items():
        if not (folder / name).exists():
            urllib.request.urlretrieve(GITHUB + path, folder / name)

    events = pd.read_csv(folder / "athlete_events_through_2026.csv")
    summer = events[events["Season"] == "Summer"]
    parts = [repair(summer[summer["Year"] == 2020], reference_2020(folder), 2020),
             repair(summer[summer["Year"] == 2024], reference_2024(folder), 2024)]
    new = pd.concat(parts, ignore_index=True)
    new["Sport"] = new["Sport"].where(~new["Event"].str.startswith("Beach Volleyball"), "Beach Volleyball")
    new["Event"] = [old_style(e, s) for e, s in zip(new["Event"], new["Sport"])]
    new["Team"] = new["NOC"]
    new = link_athletes(new, pd.read_csv("athlete_events.csv"))[COLUMNS]
    # the same athlete listed twice for one event: keep the row with the medal
    new = new.sort_values("Medal", na_position="last", kind="stable").drop_duplicates(
        ["Year", "ID", "Event"]).sort_values(["Year", "Sport", "Event", "NOC", "Name"])

    table = pd.read_csv(folder / "medal_table_summary.csv")
    table = table[(table["season"] == "Summer") & table["year"].isin([2020, 2024])]
    table = table[["year", "noc", "gold", "silver", "bronze", "total"]]

    medals = new.dropna(subset=["Medal"]).drop_duplicates(["Year", "NOC", "Event", "Medal"])
    check = table.set_index(["year", "noc"])[["total"]].join(
        medals.groupby(["Year", "NOC"]).size().rename("rebuilt").rename_axis(["year", "noc"]), how="outer").fillna(0)
    wrong = check[check["total"] != check["rebuilt"]]
    for year in [2020, 2024]:
        c = check.loc[year]
        print(f"{year}: official {int(c['total'].sum())}, rebuilt {int(c['rebuilt'].sum())}, "
              f"countries exact {int((c['total'] == c['rebuilt']).sum())}/{len(c)}, "
              f"total absolute error {int((c['total'] - c['rebuilt']).abs().sum())}")
    print(wrong.sort_values("total", ascending=False).head(15).to_string())

    Path("data").mkdir(exist_ok=True)
    new.to_csv("data/summer_2020_2024.csv", index=False)
    table.to_csv("data/official_medals_2020_2024.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
