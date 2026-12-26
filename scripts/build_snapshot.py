"""Download Série A/B results and write the committed snapshot CSV.

Source: BrazilianFootball/Data on GitHub, data under CC BY 4.0, compiled
from official CBF match sheets. Only scores, dates, and teams are kept.
"""

import csv
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import cast

BASE = "https://raw.githubusercontent.com/BrazilianFootball/Data/main/results/processed"
ROOT = Path(__file__).resolve().parent.parent

ALIASES = {
    "Athletic Club / MG": "Athletic-MG",
    "Athletic / MG": "Athletic-MG",
    "Atlético / GO": "Atlético-GO",
    "Atlético Goianiense / GO": "Atlético-GO",
    "América / MG": "América-MG",
    "América / RN": "América-RN",
    "Botafogo / RJ": "Botafogo",
    "Botafogo / SP": "Botafogo-SP",
    "Brasil / RS": "Brasil de Pelotas",
    "Gremio Novorizontino - / SP": "Novorizontino",
    "Novorizontino / SP": "Novorizontino",
    "Red Bull Bragantino / SP": "Bragantino",
    "Sao Bernardo / SP": "São Bernardo",
    "São Bernardo / SP": "São Bernardo",
    "Vasco da Gama / RJ": "Vasco",
}


def team_name(raw: str) -> str:
    """Return the canonical display name for a raw team string."""
    if raw in ALIASES:
        return ALIASES[raw]
    return raw.rsplit(" / ", 1)[0]


def fetch(division: str, season: int) -> dict[str, dict[str, object]]:
    """Fetch one season file from the source repository."""
    url = f"{BASE}/Serie_{division}_{season}_games.json"
    attempts = 5
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 fixed https source URL
                return cast("dict[str, dict[str, object]]", json.load(response))
        except urllib.error.HTTPError:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    msg = "unreachable"
    raise RuntimeError(msg)


def main() -> None:
    """Build data/matches.csv for 2013-2026, both divisions."""
    rows = []
    for season in range(2013, 2027):
        for division in ("A", "B"):
            games = fetch(division, season)
            for number, game in sorted(games.items()):
                match = re.fullmatch(r"(\d+) [Xx] (\d+)", str(game["Result"]).strip())
                if match is None:
                    msg = f"Unparsed result {game['Result']!r} in {division} {season}"
                    raise ValueError(msg)
                day = datetime.strptime(str(game["Date"]), "%d/%m/%Y").date()  # noqa: DTZ007 date only, no timezone
                rows.append(
                    {
                        "date": day.isoformat(),
                        "season": season,
                        "division": division,
                        "round": (int(number) - 1) // 10 + 1,
                        "home": team_name(str(game["Home"])),
                        "away": team_name(str(game["Away"])),
                        "home_goals": match.group(1),
                        "away_goals": match.group(2),
                    }
                )
            print(division, season, len(games))
    rows.sort(key=lambda r: (r["date"], r["division"], r["round"]))
    out = ROOT / "data" / "matches.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out, len(rows), "matches")


if __name__ == "__main__":
    main()
