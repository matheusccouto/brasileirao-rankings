# Data

`matches.csv` is a snapshot of Série A and Série B results, 2013-2026,
derived from [BrazilianFootball/Data](https://github.com/BrazilianFootball/Data),
whose data is licensed under CC BY 4.0 and compiled from official CBF
match sheets. Only date, season, division, round, teams, and score are
kept. Team names are canonicalized (for example "Atlético Goianiense"
and "Atlético / GO" both become "Atlético-GO"). Round is derived from
the source game number, ten matches per round; the 2026 Série B
promotion playoffs appear as rounds 39-40.

Rebuild with `uv run python scripts/build_snapshot.py`.

Known gaps in the source: Série A 2016 has 379 matches (the Chapecoense
match cancelled after the plane crash); Série B has 379 in 2014, 2019,
and 2020.

At runtime the app can merge the current season from the
football-data.org API when a key is configured in Streamlit secrets.
Raw API responses are never committed.
