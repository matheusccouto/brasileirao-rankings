"""Match data: committed snapshot plus optional live API merge."""

import csv
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SNAPSHOT = ROOT / "data" / "matches.csv"
API_URL = "https://api.football-data.org/v4/competitions/BSA/matches"

API_ALIASES = {
    "Athletico Paranaense": "Athletico Paranaense",
    "Atlético Goianiense": "Atlético-GO",
    "Atlético Mineiro": "Atlético Mineiro",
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
    def outcome(self) -> int:
        """0 home win, 1 draw, 2 away win. Played matches only."""
        if self.home_goals is None or self.away_goals is None:
            msg = "outcome of unplayed match"
            raise ValueError(msg)
        if self.home_goals > self.away_goals:
            return 0
        if self.home_goals == self.away_goals:
            return 1
        return 2


def load_snapshot(path: Path = SNAPSHOT) -> list[Match]:
    """Load the committed CC BY snapshot."""
    with path.open(encoding="utf-8") as handle:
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
    teams = set()
    for match in matches:
        if match.season == season and match.division == division:
            teams.add(match.home)
            teams.add(match.away)
    return sorted(teams)


def table_stats(
    matches: list[Match], season: int, teams: list[str]
) -> dict[str, dict[str, int]]:
    """Return current table numbers from played Série A matches."""
    stats = {
        team: {"points": 0, "wins": 0, "gf": 0, "ga": 0, "played": 0} for team in teams
    }
    for match in matches:
        if match.season != season or match.division != "A" or not match.played:
            continue
        if match.home not in stats or match.away not in stats:
            continue
        home_goals = match.home_goals or 0
        away_goals = match.away_goals or 0
        for team, scored, conceded in (
            (match.home, home_goals, away_goals),
            (match.away, away_goals, home_goals),
        ):
            entry = stats[team]
            entry["played"] += 1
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


def table_order(stats: dict[str, dict[str, int]]) -> list[str]:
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


def _api_team(name: str) -> str:
    return API_ALIASES.get(name, name)


def fetch_api_season(api_key: str, season: int) -> tuple[list[Match], dict[str, str]]:
    """Fetch one Série A season and team crest URLs from football-data.org."""
    request = urllib.request.Request(  # noqa: S310 fixed https API URL
        f"{API_URL}?season={season}",
        headers={"X-Auth-Token": api_key},
    )
    with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310 fixed https API URL
        payload = json.load(response)
    matches = []
    crests: dict[str, str] = {}
    for item in payload.get("matches", []):
        for side in ("homeTeam", "awayTeam"):
            crest = item[side].get("crest")
            if crest:
                crests[_api_team(item[side]["name"])] = crest
        full_time = item.get("score", {}).get("fullTime", {})
        matches.append(
            Match(
                day=date.fromisoformat(item["utcDate"][:10]),
                season=season,
                division="A",
                round=int(item.get("matchday") or 0),
                home=_api_team(item["homeTeam"]["name"]),
                away=_api_team(item["awayTeam"]["name"]),
                home_goals=full_time.get("home"),
                away_goals=full_time.get("away"),
            )
        )
    return matches, crests


def load_matches(
    api_key: str | None,
) -> tuple[list[Match], str, dict[str, str]]:
    """Snapshot matches, merged with the live season when a key is set.

    Returns the matches, a short source label for the footer, and team
    crest URLs when the API provided them. Any API failure falls back to
    the snapshot alone.
    """
    snapshot = load_snapshot()
    if api_key is None or api_key == "":
        return snapshot, "snapshot", {}
    latest = max(match.season for match in snapshot)
    for season in (latest + 1, latest):
        try:
            api_matches, crests = fetch_api_season(api_key, season)
        except urllib.error.URLError, TimeoutError, ValueError, KeyError:
            return snapshot, "snapshot", {}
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
            return rest + api_matches, "football-data.org", crests
    return snapshot, "snapshot", {}
