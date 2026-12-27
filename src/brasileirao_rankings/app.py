"""Streamlit app: Brasileirão ratings and season probabilities."""

import html
from datetime import date

import streamlit as st

from brasileirao_rankings import models
from brasileirao_rankings.crests import CRESTS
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
STYLE = """
<style>
.ranking-wrap {overflow-x: auto;}
table.ranking {width: 100%; min-width: 820px; border-collapse: collapse;
  font-size: 0.95rem;}
table.ranking th {text-align: left; font-weight: 600; padding: 0.45rem 0.6rem;
  border: none; border-bottom: 2px solid rgba(128,128,128,0.35);}
table.ranking td {padding: 0.38rem 0.6rem; vertical-align: middle;
  border: none; border-bottom: 1px solid rgba(128,128,128,0.18);}
table.ranking td.rank {width: 2.2rem; color: gray;}
table.ranking .num {text-align: right;}
table.ranking td.heat {width: 7rem;}
table.ranking img {height: 22px; width: 22px; object-fit: contain;
  vertical-align: -6px; margin-right: 0.45rem;}
@media (max-width: 640px) {
  table.ranking {font-size: 0.85rem;}
  table.ranking td, table.ranking th {padding: 0.3rem 0.35rem;}
  table.ranking img {height: 16px; width: 16px; margin-right: 0.3rem;}
}
</style>
"""


def _pct(value: float) -> str:
    return f"{100 * value:.1f}".removesuffix(".0")


def _distribution(probs: list[float]) -> str:
    """Mini histogram of final-position probability, 1st left to 20th."""
    peak = max(probs) or 1.0
    bars = []
    for i, prob in enumerate(probs):
        height = 22 * prob / peak
        bars.append(
            f'<rect x="{i * 7}" y="{22 - height:.1f}" width="5" '
            f'height="{height:.1f}"><title>{i + 1}º: {_pct(prob)}%</title></rect>'
        )
    return (
        '<svg width="140" height="22" fill="#e67e22" aria-hidden="true">'
        + "".join(bars)
        + "</svg>"
    )


def _heat(prob: float) -> str:
    return f' style="background: rgba(230,126,34,{0.75 * prob:.2f})"'


@st.cache_data(ttl=3600)
def _load(api_key: str | None) -> tuple[list[Match], str]:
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
    matches, source = _load(_api_key())
    seasons = sorted(
        {match.season for match in matches if match.division == "A"}, reverse=True
    )
    left, middle, right = st.columns([1, 2, 1])
    season = left.selectbox("Temporada", seasons, index=0)
    season_matches = [
        match for match in matches if match.season == season and match.division == "A"
    ]
    played_rounds = [match.round for match in season_matches if match.played]
    last_round = max(played_rounds) if played_rounds else 0
    round_number = middle.slider(
        "Rodada", 0, max(last_round, 1), last_round, help="0 = pré-temporada"
    )
    sort_by = right.segmented_control(
        "Ordenar por", ["Pontos", "Rating"], default="Pontos"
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
    shown = (
        order if sort_by != "Rating" else sorted(teams, key=lambda t: rating_rank[t])
    )
    rows = []
    for team in shown:
        entry = probabilities[team]
        crest = CRESTS.get(team)
        image = f'<img src="{crest}" alt="">' if crest is not None else ""
        champion = entry["champion"]
        relegation = entry["relegation"]
        rows.append(
            "<tr>"
            f'<td class="rank">{table_position[team]}</td>'
            f"<td>{image}{html.escape(team)}</td>"
            f'<td class="num">{stats[team]["points"]}</td>'
            f'<td class="num">{fit.rating(team):.2f}</td>'
            f'<td class="num">{entry["expected_points"]:.0f}</td>'
            f"<td>{_distribution(entry['position_probs'])}</td>"
            f'<td class="num heat"{_heat(champion)}>{_pct(champion)}</td>'
            f'<td class="num heat"{_heat(relegation)}>{_pct(relegation)}</td>'
            "</tr>"
        )
    heads = (
        "".join(
            f'<th class="num">{name}</th>'
            for name in ("Pontos", "Rating", "Pts. proj.")
        )
        + "<th>Toda posição</th>"
        + '<th class="num">Título %</th><th class="num">Rebaixamento %</th>'
    )
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        '<div class="ranking-wrap"><table class="ranking">'
        f"<tr><th></th><th>Time</th>{heads}</tr>{''.join(rows)}</table></div>",
        unsafe_allow_html=True,
    )
    last_day = max(match.day for match in matches if match.played)
    credit = (
        "Football data provided by the Football-Data.org API."
        if source == "football-data.org"
        else "Snapshot BrazilianFootball/Data, CC BY 4.0."
    )
    st.caption(
        "Rating: saldo de gols esperado contra um time médio "
        f"em campo neutro. Dados até {last_day.strftime('%d/%m/%Y')}. {credit}"
    )


if __name__ == "__main__":
    main()
