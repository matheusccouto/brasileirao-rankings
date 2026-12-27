"""Tests for data, models, and simulation."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from brasileirao_rankings import models
from brasileirao_rankings.data import (
    Match,
    TableStats,
    load_snapshot,
    season_teams,
    table_stats,
)
from brasileirao_rankings.simulate import simulate

APP_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "brasileirao_rankings" / "app.py"
)


def synthetic_matches() -> list[Match]:
    """Two seasons, four teams, one clearly stronger."""
    matches = []
    teams = ["Strong", "Mid A", "Mid B", "Weak"]
    day = date(2024, 4, 1)
    for season in (2024, 2025):
        for round_number in range(1, 13):
            for i, home in enumerate(teams):
                away = teams[(i + round_number) % len(teams)]
                if home == away:
                    continue
                home_goals = 3 if home == "Strong" else 0 if home == "Weak" else 1
                away_goals = 3 if away == "Strong" else 0 if away == "Weak" else 1
                matches.append(
                    Match(
                        day=day,
                        season=season,
                        division="A",
                        round=round_number,
                        home=home,
                        away=away,
                        home_goals=home_goals,
                        away_goals=away_goals,
                    )
                )
            day += timedelta(days=7)
    return matches


def test_snapshot_shape() -> None:
    """Snapshot covers 2013-2026 with 380 Série A matches most seasons."""
    matches = load_snapshot()
    assert len(matches) == 10640
    assert len(season_teams(matches, 2026)) == 20
    assert all(match.played for match in matches)


def test_models_rank_strong_team_first() -> None:
    """Every model family puts the dominant team on top."""
    matches = synthetic_matches()
    cutoff = date(2026, 1, 1)
    fits = [
        models.fit_elo(matches, 20.0, 0.3),
        models.fit_ridge_gd(matches, 2.0, None, cutoff),
        models.fit_poisson(matches, 2.0, None, cutoff),
        models.fit_poisson(matches, 2.0, 270.0, cutoff, dixon_coles=True),
    ]
    for fit in fits:
        best = max(fit.ratings, key=lambda team: fit.ratings[team])
        assert best == "Strong"
        assert fit.diff("Strong", "Weak") > fit.diff("Weak", "Strong")


def test_poisson_probs_sum_to_one() -> None:
    """1X2 probabilities are a distribution, with and without correction."""
    for rho in (0.0, -0.1, 0.05):
        probs = models.poisson_probs(1.6, 1.1, rho)
        assert probs.sum() == pytest.approx(1.0)
        assert (probs > 0).all()
    assert models.poisson_probs(2.5, 0.5)[0] > models.poisson_probs(0.5, 2.5)[0]


def test_ordered_logit_mapping() -> None:
    """Mapping learns that larger differences mean more home wins."""
    rng = np.random.default_rng(0)
    diffs = rng.normal(0, 1, 4000)
    latent = diffs + rng.logistic(size=4000)
    outcomes = np.where(latent > 0.4, 0, np.where(latent < -0.4, 2, 1))
    params = models.fit_ordered_logit(diffs, outcomes)
    probs = models.ordered_logit_probs(np.array([-2.0, 0.0, 2.0]), params)
    assert probs[2, 0] > probs[1, 0] > probs[0, 0]
    assert probs[0, 2] > probs[2, 2]


def test_simulation_zones() -> None:
    """Zone probabilities sum to the number of spots."""
    teams = [f"Team {i}" for i in range(20)]
    empty: TableStats = {"points": 0, "wins": 0, "gf": 0, "ga": 0}
    stats = dict.fromkeys(teams, empty)
    fixtures = [
        Match(date(2026, 5, 1), 2026, "A", 1, teams[i], teams[19 - i], None, None)
        for i in range(10)
    ]
    result = simulate(teams, stats, fixtures, [(1.4, 1.1)] * 10, simulations=2000)
    assert sum(probs[0] for probs in result.values()) == pytest.approx(1.0)
    assert sum(sum(probs[-4:]) for probs in result.values()) == pytest.approx(4.0)
    for probs in result.values():
        assert sum(probs) == pytest.approx(1.0)


def test_table_stats() -> None:
    """Table numbers from played matches."""
    matches = synthetic_matches()
    season = [m for m in matches if m.season == 2025]
    stats = table_stats(season, ["Strong", "Mid A", "Mid B", "Weak"])
    assert stats["Strong"]["points"] > stats["Weak"]["points"]


def test_app_renders() -> None:
    """App renders title and table without exceptions."""
    at = AppTest.from_file(APP_PATH).run(timeout=60)
    assert not at.exception
    assert at.header[0].value == "Ranking do Brasileirão"
    assert any("Flamengo" in m.value for m in at.markdown)
