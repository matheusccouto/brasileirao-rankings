"""Streamlit app: Brasileirão ratings and season probabilities."""

from datetime import date

import streamlit as st

from brasileirao_rankings import models
from brasileirao_rankings.data import (
    Match,
    load_matches,
    season_teams,
    table_order,
    table_stats,
)
from brasileirao_rankings.simulate import simulate

# Frozen by scripts/benchmark.py dev; see BENCHMARK.md and results/.
PENALTY = 2.0
HALF_LIFE = 270.0
SIM_MAP = {"gd_slope": 1.0856, "gd_intercept": -0.0776, "total_goals": 2.3205}


@st.cache_data(ttl=3600)
def _load(api_key: str | None) -> tuple[list[Match], str, dict[str, str]]:
    return load_matches(api_key)


def _api_key() -> str | None:
    try:
        value = st.secrets.get("FOOTBALL_DATA_API_KEY")
    except Exception:  # noqa: BLE001 - no secrets file configured
        return None
    return str(value) if value else None


def _lambdas(fit: models.Fit, home: str, away: str) -> tuple[float, float]:
    goal_diff = SIM_MAP["gd_slope"] * fit.diff(home, away) + SIM_MAP["gd_intercept"]
    total = max(SIM_MAP["total_goals"], abs(goal_diff) + 0.4)
    return (total + goal_diff) / 2.0, (total - goal_diff) / 2.0


def main() -> None:
    """Render the ranking table for a season and round cutoff."""
    st.set_page_config(page_title="Ranking do Brasileirão", layout="wide")
    st.header("Ranking do Brasileirão")
    matches, source, crests = _load(_api_key())
    seasons = sorted(
        {match.season for match in matches if match.division == "A"}, reverse=True
    )
    left, right = st.columns(2)
    season = left.selectbox("Temporada", seasons, index=0)
    season_matches = [
        match for match in matches if match.season == season and match.division == "A"
    ]
    played_rounds = [match.round for match in season_matches if match.played]
    last_round = max(played_rounds) if played_rounds else 0
    round_number = right.slider(
        "Rodada", 0, max(last_round, 1), last_round, help="0 = pré-temporada"
    )
    if round_number == 0:
        cutoff = min(match.day for match in season_matches)
        cutoff = date.fromordinal(cutoff.toordinal() - 1)
    else:
        round_days = [
            match.day for match in season_matches if match.round == round_number
        ]
        cutoff = max(round_days) if round_days else max(m.day for m in season_matches)
    teams = season_teams(matches, season)
    as_of = [
        match
        for match in matches
        if match.season == season
        and match.division == "A"
        and match.played
        and match.day <= cutoff
    ]
    stats = table_stats(as_of, season, teams)
    order = table_order(stats)
    table_position = {team: i + 1 for i, team in enumerate(order)}
    train = [
        match
        for match in matches
        if match.played
        and match.day <= cutoff
        and not (
            match.season == season
            and match.division == "A"
            and match.round > round_number
        )
    ]
    fit = models.fit_ridge_gd(train, PENALTY, HALF_LIFE, cutoff, None)
    fixtures = [
        match for match in season_matches if not (match.played and match.day <= cutoff)
    ]
    probabilities = simulate(
        teams,
        stats,
        fixtures,
        [_lambdas(fit, match.home, match.away) for match in fixtures],
    )
    rating_rank = {
        team: i + 1
        for i, team in enumerate(sorted(teams, key=lambda team: -fit.rating(team)))
    }
    rows = []
    for team in order:
        entry = probabilities[team]
        row: dict[str, object] = {"#": table_position[team]}
        if crests.get(team) is not None:
            row["Escudo"] = crests[team]
        row.update(
            {
                "Time": team,
                "Pontos": stats[team]["points"],
                "Rating": fit.rating(team),
                "Rating #": rating_rank[team],
                "Título %": 100 * entry["champion"],
                "Libertadores %": 100 * entry["libertadores"],
                "Sul-Americana %": 100 * entry["sul_americana"],
                "Rebaixamento %": 100 * entry["relegation"],
            }
        )
        rows.append(row)
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=640,
        row_height=30,
        column_config={
            "#": st.column_config.NumberColumn(width=48),
            "Time": st.column_config.TextColumn(pinned=True, width=200),
            "Rating": st.column_config.NumberColumn(format="%.2f", width=84),
            "Escudo": st.column_config.ImageColumn(width=48),
            "Rating #": st.column_config.NumberColumn(width=72),
            "Pontos": st.column_config.NumberColumn(width=76),
            "Título %": st.column_config.NumberColumn(format="%.1f", width=128),
            "Libertadores %": st.column_config.NumberColumn(format="%.1f", width=128),
            "Sul-Americana %": st.column_config.NumberColumn(format="%.1f", width=128),
            "Rebaixamento %": st.column_config.NumberColumn(format="%.1f", width=128),
        },
    )
    last_day = max(match.day for match in matches if match.played)
    credit = (
        "Football data provided by the Football-Data.org API."
        if source == "football-data.org"
        else "Snapshot BrazilianFootball/Data, CC BY 4.0."
    )
    st.caption(
        "Ordenado pela tabela. Rating: saldo de gols esperado contra um time médio "
        f"em campo neutro. Dados até {last_day.strftime('%d/%m/%Y')}. {credit}"
    )


if __name__ == "__main__":
    main()
