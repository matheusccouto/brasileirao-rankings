"""Streamlit app: Brasileirão ratings and season probabilities."""

import math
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
FAMILY: str = "ridge_gd"
K_FACTOR = 20.0
REGRESSION = 0.0
PENALTY = 2.0
HALF_LIFE: float | None = 270.0
PRIOR: bool = False
SIM_MAP = {"gd_slope": 1.0856, "gd_intercept": -0.0776, "total_goals": 2.3205}
MODEL_LABEL = (
    "ridge de saldo de gols no grafo de jogos, decaimento de 270 dias, sem prior"
)


@st.cache_data(ttl=3600)
def _load(api_key: str | None) -> tuple[list[Match], str]:
    return load_matches(api_key)


def _api_key() -> str | None:
    try:
        value = st.secrets.get("FOOTBALL_DATA_API_KEY")
    except Exception:  # noqa: BLE001 - no secrets file configured
        return None
    return str(value) if value else None


def _fit(matches: list[Match], season: int, cutoff: date) -> models.Fit:
    train = [match for match in matches if match.day <= cutoff and match.played]
    if FAMILY == "elo":
        return models.fit_elo(train, K_FACTOR, REGRESSION)
    if FAMILY == "ridge_gd":
        prior = (
            models.prior_center_ridge(matches, season, PENALTY, HALF_LIFE)
            if PRIOR
            else None
        )
        return models.fit_ridge_gd(train, PENALTY, HALF_LIFE, cutoff, prior)
    prior_poisson = (
        models.prior_center_poisson(matches, season, PENALTY, HALF_LIFE)
        if PRIOR
        else None
    )
    return models.fit_poisson(
        train,
        PENALTY,
        HALF_LIFE,
        cutoff,
        prior_poisson,
        dixon_coles=FAMILY == "dixon_coles",
    )


def _lambdas(fit: models.Fit, home: str, away: str) -> tuple[float, float]:
    direct = fit.expected_goals(home, away)
    if direct is not None:
        return direct
    goal_diff = SIM_MAP["gd_slope"] * fit.diff(home, away) + SIM_MAP["gd_intercept"]
    total = max(SIM_MAP["total_goals"], abs(goal_diff) + 0.4)
    return (total + goal_diff) / 2.0, (total - goal_diff) / 2.0


def _display_rating(
    fit: models.Fit, team: str
) -> tuple[float, float | None, float | None]:
    if fit.kind in ("poisson", "dixon_coles"):
        attack_goals = math.exp(fit.mu + fit.attack.get(team, 0.0))
        defense_goals = math.exp(fit.mu - fit.defense.get(team, 0.0))
        probs = models.poisson_probs(attack_goals, defense_goals)
        expected_points = float(3 * probs[0] + probs[1])
        return expected_points, attack_goals, defense_goals
    return fit.rating(team), None, None


def _footer(
    matches: list[Match], source: str, round_number: int, last_round: int
) -> None:
    """Render the explanatory captions under the table."""
    if FAMILY in ("poisson", "dixon_coles"):
        rating_text = (
            "Rating: pontos esperados contra um time médio em campo neutro. "
            "Ataque e defesa: gols marcados e sofridos esperados contra um "
            "time médio. "
        )
    elif FAMILY == "elo":
        rating_text = "Rating: Elo, com mando de campo de 80 pontos. "
    else:
        rating_text = (
            "Rating: saldo de gols esperado contra um time médio em campo neutro. "
        )
    st.caption(
        rating_text + f"Modelo: {MODEL_LABEL}, escolhido por benchmark pré-declarado "
        f"contra tabela, Elo e outros modelos. Probabilidades por simulação "
        f"dos jogos restantes; vagas de copa ignoradas e zonas não validadas "
        f"no benchmark."
    )
    last_day = max(match.day for match in matches if match.played)
    if source == "football-data.org":
        st.caption(
            f"Dados até {last_day.strftime('%d/%m/%Y')}. "
            f"Football data provided by the Football-Data.org API."
        )
    else:
        st.caption(
            f"Dados até {last_day.strftime('%d/%m/%Y')} "
            f"(snapshot BrazilianFootball/Data, CC BY 4.0, súmulas da CBF)."
        )
    if round_number < last_round:
        st.caption(f"Reconstrução com dados até a rodada {round_number}.")


def main() -> None:
    """Render the ranking table for a season and round cutoff."""
    st.set_page_config(page_title="Ranking do Brasileirão", layout="wide")
    st.title("Ranking do Brasileirão")
    matches, source = _load(_api_key())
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
        "Após a rodada", 0, max(last_round, 1), last_round, help="0 = pré-temporada"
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
    fit = _fit(
        [
            match
            for match in matches
            if not (
                match.season == season
                and match.division == "A"
                and match.round > round_number
            )
        ],
        season,
        cutoff,
    )
    fixtures = [
        match for match in season_matches if not (match.played and match.day <= cutoff)
    ]
    probabilities = simulate(
        teams,
        stats,
        fixtures,
        [_lambdas(fit, match.home, match.away) for match in fixtures],
    )
    display = {team: _display_rating(fit, team) for team in teams}
    ranked = sorted(teams, key=lambda team: -display[team][0])
    rows = []
    for position, team in enumerate(ranked, start=1):
        rating, attack, defense = display[team]
        entry = probabilities[team]
        row: dict[str, object] = {
            "#": position,
            "Time": team,
            "Rating": rating,
        }
        if attack is not None:
            row["Ataque"] = attack
            row["Defesa"] = defense
        row.update(
            {
                "Tabela": table_position[team],
                "Título %": 100 * entry["champion"],
                "Libert. %": 100 * entry["libertadores"],
                "Rebaix. %": 100 * entry["relegation"],
                "Pontos": stats[team]["points"],
                "Jogos": stats[team]["played"],
                "Sula %": 100 * entry["sul_americana"],
            }
        )
        rows.append(row)
    st.caption("Ordenado por força (rating), não pela classificação.")
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=760,
        column_config={
            "Time": st.column_config.TextColumn(pinned=True),
            "Rating": st.column_config.NumberColumn(format="%.2f"),
            "Ataque": st.column_config.NumberColumn(format="%.2f"),
            "Defesa": st.column_config.NumberColumn(format="%.2f"),
            "Título %": st.column_config.NumberColumn(format="%.1f"),
            "Libert. %": st.column_config.NumberColumn(format="%.1f"),
            "Sula %": st.column_config.NumberColumn(format="%.1f"),
            "Rebaix. %": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    _footer(matches, source, round_number, last_round)


if __name__ == "__main__":
    main()
