"""Simple team-rating models: Elo, goal-difference ridge, Poisson ridge.

Every model trains on Série A + Série B together so promoted teams carry
a rating. See BENCHMARK.md for the protocol these were compared under.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from datetime import date

    from brasileirao_rankings.data import Match

ELO_HOME = 80.0
ELO_START = 1500.0
PRIOR_SHRINK = 0.7
MAX_GOALS = 10
GRADIENT_TOL = 1e-6
STEP_TOL = 1e-8


@dataclass
class RatingFit:
    """Team ratings plus home advantage, in rating units."""

    ratings: dict[str, float]
    home_advantage: float
    default: float = 0.0

    def rating(self, team: str) -> float:
        """Rating of a team, the average if unseen."""
        return self.ratings.get(team, self.default)

    def diff(self, home: str, away: str) -> float:
        """Rating difference including home advantage."""
        return self.rating(home) - self.rating(away) + self.home_advantage


@dataclass
class PoissonFit:
    """Attack/defense ratings; rating is attack plus defense."""

    attack: dict[str, float]
    defense: dict[str, float]
    mu: float
    home_advantage: float
    rho: float = 0.0

    @property
    def ratings(self) -> dict[str, float]:
        """Combined rating per team."""
        return {team: self.attack[team] + self.defense[team] for team in self.attack}

    def rating(self, team: str) -> float:
        """Rating of a team, average (0) if unseen."""
        return self.attack.get(team, 0.0) + self.defense.get(team, 0.0)

    def diff(self, home: str, away: str) -> float:
        """Rating difference including home advantage."""
        return self.rating(home) - self.rating(away) + self.home_advantage

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        """Poisson lambdas for a match."""
        lam_home = math.exp(
            self.mu
            + self.home_advantage
            + self.attack.get(home, 0.0)
            - self.defense.get(away, 0.0)
        )
        lam_away = math.exp(
            self.mu + self.attack.get(away, 0.0) - self.defense.get(home, 0.0)
        )
        return lam_home, lam_away

    def probs(self, home: str, away: str) -> np.ndarray:
        """1X2 probabilities, with Dixon-Coles correction when rho set."""
        lam_home, lam_away = self.expected_goals(home, away)
        return poisson_probs(lam_home, lam_away, self.rho)


def _weights(matches: list[Match], cutoff: date, half_life: float | None) -> np.ndarray:
    if half_life is None:
        return np.ones(len(matches))
    ages = np.array([(cutoff - match.day).days for match in matches], dtype=float)
    return np.power(0.5, ages / half_life)


def _teams(matches: list[Match]) -> list[str]:
    return sorted({match.home for match in matches} | {match.away for match in matches})


def _hessian(idx: np.ndarray, val: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """X^T diag(weights) X for sparse design rows (idx, val)."""
    size = int(idx.max()) + 1
    columns = idx.shape[1]
    hessian = np.zeros((size, size))
    for a in range(columns):
        for b in range(a, columns):
            flat = np.bincount(
                idx[:, a] * size + idx[:, b],
                weights=weights * val[:, a] * val[:, b],
                minlength=size * size,
            ).reshape(size, size)
            hessian += flat
            if a != b:
                hessian += flat.T
    return hessian


def _gradient(idx: np.ndarray, val: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """X^T weights for sparse design rows (idx, val)."""
    return np.bincount(
        idx.ravel(),
        weights=(val * weights[:, None]).ravel(),
        minlength=int(idx.max()) + 1,
    )


def fit_elo(matches: list[Match], k_factor: float, regression: float) -> RatingFit:
    """Sequential Elo with margin multiplier and season regression."""
    ratings: dict[str, float] = {}
    season: int | None = None
    for match in sorted(matches, key=lambda m: (m.day, m.season)):
        if not match.played:
            continue
        if season is not None and match.season > season:
            for team, value in ratings.items():
                ratings[team] = value + regression * (ELO_START - value)
        season = match.season
        home_rating = ratings.get(match.home, ELO_START)
        away_rating = ratings.get(match.away, ELO_START)
        expected = 1.0 / (
            1.0 + 10.0 ** (-(home_rating - away_rating + ELO_HOME) / 400.0)
        )
        margin = match.goals[0] - match.goals[1]
        score = 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
        if abs(margin) <= 1:
            multiplier = 1.0
        elif abs(margin) == 2:  # noqa: PLR2004
            multiplier = 1.5
        else:
            multiplier = (11.0 + abs(margin)) / 8.0
        delta = k_factor * multiplier * (score - expected)
        ratings[match.home] = home_rating + delta
        ratings[match.away] = away_rating - delta
    return RatingFit(ratings, ELO_HOME, default=ELO_START)


def fit_ridge_gd(
    matches: list[Match],
    penalty: float,
    half_life: float | None,
    cutoff: date,
    prior: dict[str, float] | None = None,
) -> RatingFit:
    """Ridge regression of goal difference on team ratings (the graph)."""
    played = [match for match in matches if match.played]
    teams = _teams(played)
    index = {team: i + 2 for i, team in enumerate(teams)}
    weights = _weights(played, cutoff, half_life)
    idx = np.zeros((len(played), 4), dtype=int)
    val = np.zeros((len(played), 4))
    target = np.zeros(len(played))
    for row, match in enumerate(played):
        idx[row] = (0, 1, index[match.home], index[match.away])
        val[row] = (1.0, 1.0 if match.division == "B" else 0.0, 1.0, -1.0)
        target[row] = match.goals[0] - match.goals[1]
    size = len(teams) + 2
    hessian = _hessian(idx, val, weights)
    gradient = _gradient(idx, val, weights * target)
    pen = np.full(size, penalty * weights.sum() / 380.0)
    pen[:2] = 1e-6
    center = np.zeros(size)
    if prior is not None:
        for team, value in prior.items():
            if team in index:
                center[index[team]] = value
    theta = np.linalg.solve(hessian + np.diag(pen), gradient + pen * center)
    ratings = {team: float(theta[index[team]]) for team in teams}
    return RatingFit(ratings, float(theta[0]))


def _poisson_design(
    played: list[Match], teams: list[str], weights_match: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sparse design rows: mu, home, mu_b, attack, minus defense."""
    index = {team: i for i, team in enumerate(teams)}
    count = len(teams)
    rows = 2 * len(played)
    idx = np.zeros((rows, 5), dtype=int)
    val = np.zeros((rows, 5))
    goals = np.zeros(rows)
    weights = np.zeros(rows)
    for row, match in enumerate(played):
        is_b = 1.0 if match.division == "B" else 0.0
        home_row, away_row = 2 * row, 2 * row + 1
        idx[home_row] = (0, 1, 2, 3 + index[match.home], 3 + count + index[match.away])
        val[home_row] = (1.0, 1.0, is_b, 1.0, -1.0)
        goals[home_row] = match.goals[0]
        idx[away_row] = (0, 1, 2, 3 + index[match.away], 3 + count + index[match.home])
        val[away_row] = (1.0, 0.0, is_b, 1.0, -1.0)
        goals[away_row] = match.goals[1]
        weights[home_row] = weights[away_row] = weights_match[row]
    return idx, val, goals, weights


def _poisson_center(
    teams: list[str],
    prior: tuple[dict[str, float], dict[str, float]] | None,
    init: PoissonFit | None,
    mean_goals: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Penalty center and starting point for the Newton iterations."""
    index = {team: i for i, team in enumerate(teams)}
    count = len(teams)
    center = np.zeros(3 + 2 * count)
    if prior is not None:
        attack_prior, defense_prior = prior
        for team, value in attack_prior.items():
            if team in index:
                center[3 + index[team]] = value
        for team, value in defense_prior.items():
            if team in index:
                center[3 + count + index[team]] = value
    theta = center.copy()
    theta[0] = math.log(max(mean_goals, 0.1))
    theta[1] = 0.25
    if init is not None:
        theta[0] = init.mu
        theta[1] = init.home_advantage
        for team in teams:
            if team in init.attack:
                theta[3 + index[team]] = init.attack[team]
                theta[3 + count + index[team]] = init.defense[team]
    return center, theta


def fit_poisson(
    matches: list[Match],
    penalty: float,
    half_life: float | None,
    cutoff: date,
    prior: tuple[dict[str, float], dict[str, float]] | None = None,
    *,
    dixon_coles: bool = False,
    init: PoissonFit | None = None,
) -> PoissonFit:
    """Poisson attack/defense ridge, Newton iterations on sparse rows."""
    played = [match for match in matches if match.played]
    teams = _teams(played)
    index = {team: i for i, team in enumerate(teams)}
    count = len(teams)
    size = 3 + 2 * count
    weights_match = _weights(played, cutoff, half_life)
    idx, val, goals, weights = _poisson_design(played, teams, weights_match)
    pen = np.full(size, penalty * weights_match.sum() / 380.0)
    pen[:3] = 1e-6
    center, theta = _poisson_center(teams, prior, init, float(goals.mean()))
    for _ in range(50):
        linear = (val * theta[idx]).sum(axis=1)
        lam = np.exp(np.clip(linear, -3.0, 2.5))
        gradient = _gradient(idx, val, weights * (goals - lam))
        gradient -= pen * (theta - center)
        if np.max(np.abs(gradient)) < GRADIENT_TOL:
            break
        hessian = _hessian(idx, val, weights * lam)
        step = np.linalg.solve(hessian + np.diag(pen), gradient)
        theta += np.clip(step, -1.0, 1.0)
    attack = {team: float(theta[3 + index[team]]) for team in teams}
    defense = {team: float(theta[3 + count + index[team]]) for team in teams}
    fit = PoissonFit(attack, defense, float(theta[0]), float(theta[1]))
    if dixon_coles:
        fit.rho = _fit_rho(fit, played, weights_match)
    return fit


def _tau(
    home_goals: int, away_goals: int, lam_home: float, lam_away: float, rho: float
) -> float:
    if home_goals == 0 and away_goals == 0:
        return 1.0 - lam_home * lam_away * rho
    if home_goals == 0 and away_goals == 1:
        return 1.0 + lam_home * rho
    if home_goals == 1 and away_goals == 0:
        return 1.0 + lam_away * rho
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


def _fit_rho(fit: PoissonFit, matches: list[Match], weights: np.ndarray) -> float:
    low = [
        (match, weight)
        for match, weight in zip(matches, weights, strict=True)
        if match.goals[0] <= 1 and match.goals[1] <= 1
    ]
    home_goals = np.array([match.goals[0] for match, _ in low])
    away_goals = np.array([match.goals[1] for match, _ in low])
    low_weights = np.array([weight for _, weight in low])
    pairs = [fit.expected_goals(match.home, match.away) for match, _ in low]
    lam_home = np.array([pair[0] for pair in pairs])
    lam_away = np.array([pair[1] for pair in pairs])
    best_rho, best_value = 0.0, -math.inf
    for rho in np.arange(-0.2, 0.2001, 0.01):
        tau = np.ones(len(low))
        mask = (home_goals == 0) & (away_goals == 0)
        tau[mask] = 1.0 - lam_home[mask] * lam_away[mask] * rho
        mask = (home_goals == 0) & (away_goals == 1)
        tau[mask] = 1.0 + lam_home[mask] * rho
        mask = (home_goals == 1) & (away_goals == 0)
        tau[mask] = 1.0 + lam_away[mask] * rho
        mask = (home_goals == 1) & (away_goals == 1)
        tau[mask] = 1.0 - rho
        value = float((low_weights * np.log(np.maximum(tau, 1e-9))).sum())
        if value > best_value:
            best_rho, best_value = float(rho), value
    return best_rho


def poisson_probs(lam_home: float, lam_away: float, rho: float = 0.0) -> np.ndarray:
    """1X2 probabilities from two Poisson lambdas, optional DC correction."""
    goals = np.arange(MAX_GOALS + 1)
    log_fact = np.array([math.lgamma(g + 1) for g in goals])
    pmf_home = np.exp(goals * math.log(lam_home) - lam_home - log_fact)
    pmf_away = np.exp(goals * math.log(lam_away) - lam_away - log_fact)
    matrix = np.outer(pmf_home, pmf_away)
    if rho != 0.0:
        for home_goals in (0, 1):
            for away_goals in (0, 1):
                matrix[home_goals, away_goals] *= _tau(
                    home_goals, away_goals, lam_home, lam_away, rho
                )
    matrix = np.maximum(matrix, 0.0)
    matrix /= matrix.sum()
    return np.array(
        [
            np.tril(matrix, -1).sum(),
            np.trace(matrix),
            np.triu(matrix, 1).sum(),
        ]
    )


def _prior_window(matches: list[Match], season: int) -> tuple[list[Match], date] | None:
    """Two seasons before `season` and its first day, if any history."""
    window = [m for m in matches if season - 2 <= m.season < season]
    if not window:
        return None
    return window, min(m.day for m in matches if m.season == season)


def prior_center_ridge(
    matches: list[Match], season: int, penalty: float, half_life: float | None
) -> dict[str, float]:
    """Shrunk ratings fit on the two seasons before `season`."""
    prior = _prior_window(matches, season)
    if prior is None:
        return {}
    window, cutoff = prior
    fit = fit_ridge_gd(window, penalty, half_life, cutoff)
    return {team: PRIOR_SHRINK * value for team, value in fit.ratings.items()}


def prior_center_poisson(
    matches: list[Match], season: int, penalty: float, half_life: float | None
) -> tuple[dict[str, float], dict[str, float]]:
    """Shrunk attack/defense fit on the two seasons before `season`."""
    prior = _prior_window(matches, season)
    if prior is None:
        return {}, {}
    window, cutoff = prior
    fit = fit_poisson(window, penalty, half_life, cutoff)
    attack = {team: PRIOR_SHRINK * value for team, value in fit.attack.items()}
    defense = {team: PRIOR_SHRINK * value for team, value in fit.defense.items()}
    return attack, defense


def table_ppgs(matches: list[Match], season: int) -> dict[str, float]:
    """Points per game per team: current season, else previous season.

    Previous-season Série B points per game get a 0.6 discount. Teams
    with no history are absent; the caller supplies the league average.
    """
    current: dict[str, list[int]] = {}
    previous: dict[str, list[int]] = {}
    previous_division: dict[str, str] = {}
    for match in matches:
        if not match.played or match.season not in (season, season - 1):
            continue
        target = current if match.season == season else previous
        for team, scored, conceded in (
            (match.home, match.goals[0], match.goals[1]),
            (match.away, match.goals[1], match.goals[0]),
        ):
            entry = target.setdefault(team, [0, 0])
            entry[0] += 3 if scored > conceded else 1 if scored == conceded else 0
            entry[1] += 1
            if match.season == season - 1:
                previous_division[team] = match.division
    result = {}
    for team in set(current) | set(previous):
        if team in current:
            points, played = current[team]
            result[team] = points / played
        else:
            points, played = previous[team]
            value = points / played
            if previous_division[team] == "B":
                value -= 0.6
            result[team] = value
    return result


def base_rates(matches: list[Match]) -> np.ndarray:
    """Historical Série A 1X2 frequencies."""
    counts = np.ones(3)
    for match in matches:
        if match.division == "A" and match.played:
            counts[match.outcome] += 1
    return counts / counts.sum()


def fit_ordered_logit(diffs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Fit scale and cutpoints mapping rating difference to 1X2.

    Differences are standardized first, so the optimizer behaves the
    same for Elo-scale and goal-difference-scale ratings. The returned
    parameters carry the standardization for ordered_logit_probs.
    """
    mean = float(diffs.mean())
    std = float(diffs.std()) or 1.0
    standardized = (diffs - mean) / std
    params = np.array([0.0, -0.4, 0.4])  # log scale, c1, log gap

    def loss(p: np.ndarray) -> float:
        probs = _ordered_logit_standardized(standardized, p)
        picked = probs[np.arange(len(outcomes)), outcomes]
        return float(-np.log(np.maximum(picked, 1e-12)).sum())

    for _ in range(60):
        gradient = np.zeros(3)
        hessian = np.zeros((3, 3))
        base = loss(params)
        for i in range(3):
            step = np.zeros(3)
            step[i] = 1e-5
            gradient[i] = (loss(params + step) - loss(params - step)) / 2e-5
            hessian[i, i] = (
                loss(params + step) - 2 * base + loss(params - step)
            ) / 1e-10
            for j in range(i + 1, 3):
                other = np.zeros(3)
                other[j] = 1e-5
                hessian[i, j] = hessian[j, i] = (
                    loss(params + step + other)
                    - loss(params + step - other)
                    - loss(params - step + other)
                    + loss(params - step - other)
                ) / 4e-10
        try:
            update = np.linalg.solve(hessian + 1e-6 * np.eye(3), gradient)
        except np.linalg.LinAlgError:
            break
        params -= np.clip(update, -0.5, 0.5)
        if np.max(np.abs(update)) < STEP_TOL:
            break
    return np.array([*params, mean, std])


def _ordered_logit_standardized(
    standardized: np.ndarray, params: np.ndarray
) -> np.ndarray:
    scale = math.exp(params[0])
    cut_low = params[1]
    cut_high = params[1] + math.exp(params[2])
    latent = np.clip(scale * standardized, -30.0, 30.0)
    p_away = 1.0 / (1.0 + np.exp(-(cut_low - latent)))
    p_not_home = 1.0 / (1.0 + np.exp(-(cut_high - latent)))
    p_draw = np.maximum(p_not_home - p_away, 1e-9)
    p_home = np.maximum(1.0 - p_not_home, 1e-9)
    probs = np.column_stack([p_home, p_draw, p_away])
    return probs / probs.sum(axis=1, keepdims=True)


def ordered_logit_probs(diffs: np.ndarray, params: np.ndarray) -> np.ndarray:
    """1X2 probabilities from rating differences and fitted params."""
    standardized = (diffs - params[3]) / params[4]
    return _ordered_logit_standardized(standardized, params)


def fit_temperature(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """One-parameter calibration: probs raised to 1/T, renormalized."""
    best_temp, best_loss = 1.0, math.inf
    for temp in np.arange(0.5, 2.51, 0.05):
        calibrated = apply_temperature(probs, float(temp))
        picked = calibrated[np.arange(len(outcomes)), outcomes]
        loss = float(-np.log(np.maximum(picked, 1e-12)).sum())
        if loss < best_loss:
            best_temp, best_loss = float(temp), loss
    return best_temp


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    """Apply temperature calibration to probability rows."""
    scaled = np.power(np.maximum(probs, 1e-12), 1.0 / temp)
    return scaled / scaled.sum(axis=1, keepdims=True)
