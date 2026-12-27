"""Monte Carlo simulation of the remaining fixtures."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from brasileirao_rankings.data import Match

SULA_SPOTS = 6
SULA_MAX_POSITION = 16
ZONES = {
    "champion": (1, 1),
    "relegation": (17, 20),
}


def simulate(
    teams: list[str],
    stats: dict[str, dict[str, int]],
    fixtures: list[Match],
    lambdas: list[tuple[float, float]],
    *,
    simulations: int = 20000,
    seed: int = 0,
    libertadores_fill: int = 6,
    external_qualified: frozenset[str] = frozenset(),
) -> dict[str, dict[str, float]]:
    """Zone probabilities and expected points per team.

    Tiebreakers: points, wins, goal difference, goals for, then random.
    Libertadores: external qualifiers (cup or continental champions)
    plus the first ``libertadores_fill`` other teams in league order, so
    a spot freed by an already-qualified team passes down the table.
    Sul-Americana: the next six teams not in the Libertadores, down to
    16th place.
    """
    index = {team: i for i, team in enumerate(teams)}
    count = len(teams)
    rng = np.random.default_rng(seed)
    points = np.tile(
        np.array([stats[team]["points"] for team in teams], dtype=float),
        (simulations, 1),
    )
    wins = np.tile(
        np.array([stats[team]["wins"] for team in teams], dtype=float),
        (simulations, 1),
    )
    goals_for = np.tile(
        np.array([stats[team]["gf"] for team in teams], dtype=float),
        (simulations, 1),
    )
    goals_against = np.tile(
        np.array([stats[team]["ga"] for team in teams], dtype=float),
        (simulations, 1),
    )
    if fixtures:
        lam_home = np.array([pair[0] for pair in lambdas])
        lam_away = np.array([pair[1] for pair in lambdas])
        home_goals = rng.poisson(lam_home, size=(simulations, len(fixtures)))
        away_goals = rng.poisson(lam_away, size=(simulations, len(fixtures)))
        home_idx = np.array([index[match.home] for match in fixtures])
        away_idx = np.array([index[match.away] for match in fixtures])
        home_indicator = np.zeros((len(fixtures), count))
        away_indicator = np.zeros((len(fixtures), count))
        home_indicator[np.arange(len(fixtures)), home_idx] = 1.0
        away_indicator[np.arange(len(fixtures)), away_idx] = 1.0
        home_win = (home_goals > away_goals).astype(float)
        draw = (home_goals == away_goals).astype(float)
        away_win = (home_goals < away_goals).astype(float)
        points += (3 * home_win + draw) @ home_indicator
        points += (3 * away_win + draw) @ away_indicator
        wins += home_win @ home_indicator + away_win @ away_indicator
        goals_for += home_goals @ home_indicator + away_goals @ away_indicator
        goals_against += away_goals @ home_indicator + home_goals @ away_indicator
    goal_diff = goals_for - goals_against
    score = (
        points * 1e9
        + wins * 1e7
        + (goal_diff + 200) * 1e4
        + goals_for * 10
        + rng.random((simulations, count)) * 9
    )
    order = np.argsort(-score, axis=1)
    positions = np.empty_like(order)
    rows = np.arange(simulations)[:, None]
    positions[rows, order] = np.arange(1, count + 1)[None, :]
    external = np.array([team in external_qualified for team in teams])
    in_order_external = external[order]
    league_fill = (~in_order_external).cumsum(axis=1) <= libertadores_fill
    libertadores_sorted = in_order_external | league_fill
    sula_sorted = (
        ((~libertadores_sorted).cumsum(axis=1) <= SULA_SPOTS)
        & ~libertadores_sorted
        & (np.arange(1, count + 1)[None, :] <= SULA_MAX_POSITION)
    )
    libertadores = np.empty_like(libertadores_sorted)
    sul_americana = np.empty_like(sula_sorted)
    libertadores[rows, order] = libertadores_sorted
    sul_americana[rows, order] = sula_sorted
    result: dict[str, dict[str, float]] = {}
    for team in teams:
        column = positions[:, index[team]]
        entry = {
            zone: float(np.mean((column >= low) & (column <= high)))
            for zone, (low, high) in ZONES.items()
        }
        entry["libertadores"] = float(libertadores[:, index[team]].mean())
        entry["sul_americana"] = float(sul_americana[:, index[team]].mean())
        entry["expected_points"] = float(points[:, index[team]].mean())
        entry["expected_position"] = float(column.mean())
        result[team] = entry
    return result
