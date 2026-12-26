"""Monte Carlo simulation of the remaining fixtures."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from brasileirao_rankings.data import Match

ZONES = {
    "champion": (1, 1),
    "libertadores": (1, 6),
    "sul_americana": (7, 12),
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
) -> dict[str, dict[str, float]]:
    """Zone probabilities and expected points per team.

    Tiebreakers: points, wins, goal difference, goals for, then random.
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
    result: dict[str, dict[str, float]] = {}
    for team in teams:
        column = positions[:, index[team]]
        entry = {
            zone: float(np.mean((column >= low) & (column <= high)))
            for zone, (low, high) in ZONES.items()
        }
        entry["expected_points"] = float(points[:, index[team]].mean())
        entry["expected_position"] = float(column.mean())
        result[team] = entry
    return result
