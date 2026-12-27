"""Match data: committed snapshot plus optional live API merge."""

import csv
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parent.parent.parent
SNAPSHOT = ROOT / "data" / "matches.csv"
API_URL = "https://api.football-data.org/v4/competitions/BSA/matches"

API_ALIASES = {
    "Atlético Goianiense": "Atlético-GO",
    "Botafogo FR": "Botafogo",
    "CR Vasco da Gama": "Vasco",
    "EC Bahia": "Bahia",
    "EC Juventude": "Juventude",
    "EC Vitória": "Vitória",
    "Fluminense FC": "Fluminense",
    "Fortaleza EC": "Fortaleza",
    "Grêmio FBPA": "Grêmio",
    "Mirassol FC": "Mirassol",
    "RB Bragantino": "Bragantino",
    "SC Corinthians Paulista": "Corinthians",
    "SC Internacional": "Internacional",
    "SE Palmeiras": "Palmeiras",
    "Santos FC": "Santos",
    "São Paulo FC": "São Paulo",
    "Sport Club do Recife": "Sport",
}


@dataclass(frozen=True)
class Match:
    """One match; goals are None for unplayed fixtures."""

    day: date
    season: int
    division: str
    round: int
    home: str
    away: str
    home_goals: int | None
    away_goals: int | None

    @property
    def played(self) -> bool:
        """Whether the match has a result."""
        return self.home_goals is not None and self.away_goals is not None

    @property
    def goals(self) -> tuple[int, int]:
        """(home, away) goals. Played matches only."""
        if self.home_goals is None or self.away_goals is None:
            msg = "goals of unplayed match"
            raise ValueError(msg)
        return self.home_goals, self.away_goals

    @property
    def outcome(self) -> int:
        """0 home win, 1 draw, 2 away win. Played matches only."""
        home_goals, away_goals = self.goals
        if home_goals > away_goals:
            return 0
        if home_goals == away_goals:
            return 1
        return 2


def load_snapshot() -> list[Match]:
    """Load the committed CC BY snapshot."""
    with SNAPSHOT.open(encoding="utf-8") as handle:
        return [
            Match(
                day=date.fromisoformat(row["date"]),
                season=int(row["season"]),
                division=row["division"],
                round=int(row["round"]),
                home=row["home"],
                away=row["away"],
                home_goals=int(row["home_goals"]),
                away_goals=int(row["away_goals"]),
            )
            for row in csv.DictReader(handle)
        ]


def season_teams(matches: list[Match], season: int, division: str = "A") -> list[str]:
    """Teams in one season and division, sorted by name."""
    return sorted(
        {
            team
            for match in matches
            if match.season == season and match.division == division
            for team in (match.home, match.away)
        }
    )


class TableStats(TypedDict):
    """Current table numbers for one team."""

    points: int
    wins: int
    gf: int
    ga: int


def table_stats(matches: list[Match], teams: list[str]) -> dict[str, TableStats]:
    """Table numbers from played matches the caller already selected."""
    stats: dict[str, TableStats] = {
        team: {"points": 0, "wins": 0, "gf": 0, "ga": 0} for team in teams
    }
    for match in matches:
        home_goals, away_goals = match.goals
        for team, scored, conceded in (
            (match.home, home_goals, away_goals),
            (match.away, away_goals, home_goals),
        ):
            entry = stats[team]
            entry["gf"] += scored
            entry["ga"] += conceded
        if home_goals > away_goals:
            stats[match.home]["points"] += 3
            stats[match.home]["wins"] += 1
        elif home_goals == away_goals:
            stats[match.home]["points"] += 1
            stats[match.away]["points"] += 1
        else:
            stats[match.away]["points"] += 3
            stats[match.away]["wins"] += 1
    return stats


def table_order(stats: dict[str, TableStats]) -> list[str]:
    """Teams ordered by points, wins, goal difference, goals for."""
    return sorted(
        stats,
        key=lambda team: (
            -stats[team]["points"],
            -stats[team]["wins"],
            -(stats[team]["gf"] - stats[team]["ga"]),
            -stats[team]["gf"],
            team,
        ),
    )


def fetch_api_season(api_key: str, season: int) -> list[Match]:
    """Fetch one Série A season (results and fixtures) from football-data.org."""
    request = urllib.request.Request(  # noqa: S310 fixed https API URL
        f"{API_URL}?season={season}",
        headers={"X-Auth-Token": api_key},
    )
    with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310 fixed https API URL
        payload = json.load(response)
    matches = []
    for item in payload.get("matches", []):
        full_time = item.get("score", {}).get("fullTime", {})
        matches.append(
            Match(
                day=date.fromisoformat(item["utcDate"][:10]),
                season=season,
                division="A",
                round=int(item.get("matchday") or 0),
                home=API_ALIASES.get(
                    item["homeTeam"]["name"], item["homeTeam"]["name"]
                ),
                away=API_ALIASES.get(
                    item["awayTeam"]["name"], item["awayTeam"]["name"]
                ),
                home_goals=full_time.get("home"),
                away_goals=full_time.get("away"),
            )
        )
    return matches


def load_matches(api_key: str | None) -> tuple[list[Match], str]:
    """Snapshot matches, merged with the live season when a key is set.

    Returns the matches and a short source label for the footer. Any API
    failure falls back to the snapshot alone.
    """
    snapshot = load_snapshot()
    if api_key is None:
        return snapshot, "snapshot"
    latest = max(match.season for match in snapshot)
    for season in (latest + 1, latest):
        try:
            api_matches = fetch_api_season(api_key, season)
        except urllib.error.URLError, TimeoutError, ValueError, KeyError:
            return snapshot, "snapshot"
        played = [match for match in api_matches if match.played]
        snapshot_played = [
            match
            for match in snapshot
            if match.season == season and match.division == "A"
        ]
        if api_matches and len(played) >= len(snapshot_played):
            rest = [
                match
                for match in snapshot
                if not (match.season == season and match.division == "A")
            ]
            return rest + api_matches, "football-data.org"
    return snapshot, "snapshot"
