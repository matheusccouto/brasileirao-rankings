"""Monte Carlo simulation of the remaining fixtures."""

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from brasileirao_rankings.data import Match, TableStats


def simulate(
    teams: list[str],
    stats: dict[str, TableStats],
    fixtures: list[Match],
    lambdas: list[tuple[float, float]],
    *,
    simulations: int = 20000,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Final-position probability distribution per team.

    Tiebreakers: points, wins, goal difference, goals for, then random.
    Any zone chance is a sum over positions; no cup is modeled.
    """
    index = {team: i for i, team in enumerate(teams)}
    count = len(teams)
    rng = np.random.default_rng(seed)

    def tiled(key: Literal["points", "wins", "gf", "ga"]) -> np.ndarray:
        return np.tile(
            np.array([stats[team][key] for team in teams], dtype=float),
            (simulations, 1),
        )

    points, wins = tiled("points"), tiled("wins")
    goals_for, goals_against = tiled("gf"), tiled("ga")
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
    # Lexicographic tiebreakers packed into one score; the random
    # term below 9 only breaks exact ties, and only mid-season.
    goal_diff = goals_for - goals_against
    score = (
        points * 1e9
        + wins * 1e7
        + (goal_diff + 200) * 1e4
        + goals_for * 10
        + rng.random((simulations, count)) * (9 if fixtures else 0)
    )
    order = np.argsort(-score, axis=1)
    positions = np.empty_like(order)
    rows = np.arange(simulations)[:, None]
    positions[rows, order] = np.arange(1, count + 1)[None, :]
    return {
        team: [
            float(np.mean(positions[:, index[team]] == position))
            for position in range(1, count + 1)
        ]
        for team in teams
    }
