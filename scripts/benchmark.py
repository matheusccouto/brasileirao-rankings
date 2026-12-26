"""Rolling-origin benchmark. Protocol: BENCHMARK.md.

Usage: benchmark.py dev|test
dev generates 2014-2021 predictions, scores 2017-2021, freezes selection.
test generates 2022-2026 predictions and scores them once.
"""

import json
import sys
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from datetime import date
from pathlib import Path

import numpy as np

from brasileirao_rankings import models
from brasileirao_rankings.data import Match, load_snapshot, season_teams

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class Variant:
    """One model configuration in the predeclared grid."""

    name: str
    family: str
    k_factor: float = 20.0
    regression: float = 0.0
    penalty: float = 2.0
    half_life: float | None = None
    prior: bool = False

    def simplicity(self) -> tuple[int, bool, bool, float, float, bool]:
        """Total simplicity order from BENCHMARK.md."""
        family_rank = {
            "elo": 0,
            "ridge_gd": 1,
            "poisson": 2,
            "dixon_coles": 3,
        }[self.family]
        return (
            family_rank,
            self.prior,
            self.half_life is not None,
            -self.penalty,
            -self.k_factor,
            self.regression == 0.0,
        )


def variants() -> list[Variant]:
    """Return the full predeclared grid plus yardsticks."""
    grid = [Variant("base_rates", "base_rates"), Variant("table", "table")]
    grid.extend(
        Variant(
            f"elo_k{int(k_factor)}_r{regression}",
            "elo",
            k_factor=k_factor,
            regression=regression,
        )
        for k_factor in (10.0, 20.0, 30.0)
        for regression in (0.0, 0.3)
    )
    for family in ("ridge_gd", "poisson", "dixon_coles"):
        label = "ridge" if family == "ridge_gd" else family
        grid.extend(
            Variant(
                f"{label}_p{int(penalty)}_{decay}_{prior_label}",
                family,
                penalty=penalty,
                half_life=half_life,
                prior=prior,
            )
            for penalty in (2.0, 10.0)
            for half_life, decay in ((None, "nodecay"), (270.0, "hl270"))
            for prior, prior_label in ((False, "noprior"), (True, "prior"))
        )
    return grid


def promoted_teams(matches: list[Match], season: int) -> set[str]:
    """Série A teams that played Série B the previous season."""
    current = set(season_teams(matches, season, "A"))
    previous_b = set(season_teams(matches, season - 1, "B"))
    return current & previous_b


@dataclass
class _Caches:
    """Per-variant caches across cutoffs."""

    ridge_prior: dict[int, dict[str, float]]
    poisson_prior: dict[int, tuple[dict[str, float], dict[str, float]]]
    warm_start: models.Fit | None = None


@dataclass(frozen=True)
class _Cutoff:
    """One rolling-origin cutoff."""

    season: int
    day: date
    train: list[Match]


def _fit_at_cutoff(
    matches: list[Match],
    variant: Variant,
    cutoff: _Cutoff,
    caches: _Caches,
) -> tuple[models.Fit | None, dict[str, float], np.ndarray | None]:
    """Fit one variant at one cutoff; returns fit, table PPGs, base rates."""
    train, season, day = cutoff.train, cutoff.season, cutoff.day
    if variant.family == "base_rates":
        return None, {}, models.base_rates(train)
    if variant.family == "table":
        return None, models.table_ppgs(train, season), None
    if variant.family == "elo":
        return models.fit_elo(train, variant.k_factor, variant.regression), {}, None
    if variant.family == "ridge_gd":
        prior = None
        if variant.prior:
            if season not in caches.ridge_prior:
                caches.ridge_prior[season] = models.prior_center_ridge(
                    matches, season, variant.penalty, variant.half_life
                )
            prior = caches.ridge_prior[season]
        fit = models.fit_ridge_gd(train, variant.penalty, variant.half_life, day, prior)
        return fit, {}, None
    poisson_prior = None
    if variant.prior:
        if season not in caches.poisson_prior:
            caches.poisson_prior[season] = models.prior_center_poisson(
                matches, season, variant.penalty, variant.half_life
            )
        poisson_prior = caches.poisson_prior[season]
    fit = models.fit_poisson(
        train,
        variant.penalty,
        variant.half_life,
        day,
        poisson_prior,
        dixon_coles=variant.family == "dixon_coles",
        init=caches.warm_start,
    )
    caches.warm_start = fit
    return fit, {}, None


def generate(
    matches: list[Match], variant: Variant, seasons: range
) -> dict[str, np.ndarray]:
    """Rolling-origin predictions for one variant and season range."""
    records: dict[str, list[object]] = {
        "season": [],
        "round": [],
        "outcome": [],
        "gd": [],
        "total_goals": [],
        "promoted": [],
        "diff": [],
        "probs": [],
    }
    caches = _Caches(ridge_prior={}, poisson_prior={})
    for season in seasons:
        promoted = promoted_teams(matches, season)
        season_matches = [
            m for m in matches if m.season == season and m.division == "A"
        ]
        for round_number in range(1, 39):
            round_matches = [m for m in season_matches if m.round == round_number]
            if not round_matches:
                continue
            cutoff = min(m.day for m in round_matches)
            train = [
                m
                for m in matches
                if m.day < cutoff
                and not (
                    m.season == season and m.division == "A" and m.round >= round_number
                )
            ]
            fit, ppgs, rates = _fit_at_cutoff(
                matches, variant, _Cutoff(season, cutoff, train), caches
            )
            for match in round_matches:
                records["season"].append(season)
                records["round"].append(round_number)
                records["outcome"].append(match.outcome)
                records["gd"].append((match.home_goals or 0) - (match.away_goals or 0))
                records["total_goals"].append(
                    (match.home_goals or 0) + (match.away_goals or 0)
                )
                records["promoted"].append(
                    match.home in promoted or match.away in promoted
                )
                if rates is not None:
                    records["diff"].append(0.0)
                    records["probs"].append(rates)
                elif variant.family == "table":
                    diff = ppgs.get(match.home, 1.35) - ppgs.get(match.away, 1.35)
                    records["diff"].append(diff)
                    records["probs"].append(np.zeros(3))
                elif fit is not None and variant.family in ("poisson", "dixon_coles"):
                    records["diff"].append(fit.diff(match.home, match.away))
                    records["probs"].append(fit.probs(match.home, match.away))
                elif fit is not None:
                    records["diff"].append(fit.diff(match.home, match.away))
                    records["probs"].append(np.zeros(3))
    return {key: np.array(value) for key, value in records.items()}


def calibrated_probs(
    variant: Variant, records: dict[str, np.ndarray], season: int
) -> np.ndarray:
    """Probabilities for one season, calibration from the prior 3 seasons."""
    mask = records["season"] == season
    if variant.family == "base_rates":
        return records["probs"][mask]
    train_mask = (records["season"] >= season - 3) & (records["season"] < season)
    if variant.family in ("poisson", "dixon_coles"):
        temp = models.fit_temperature(
            records["probs"][train_mask], records["outcome"][train_mask]
        )
        return models.apply_temperature(records["probs"][mask], temp)
    params = models.fit_ordered_logit(
        records["diff"][train_mask], records["outcome"][train_mask]
    )
    return models.ordered_logit_probs(records["diff"][mask], params)


class ScoreResult(TypedDict):
    """Metrics for one variant over a season range."""

    matches: int
    log_loss: float
    rps: float
    per_season: dict[str, float]
    promoted_matches_log_loss: float
    log_loss_per_match: np.ndarray
    probs: np.ndarray
    mask: np.ndarray


def score(
    variant: Variant, records: dict[str, np.ndarray], seasons: range
) -> ScoreResult:
    """Log loss, RPS, and breakdowns over the given seasons."""
    probs = np.vstack([calibrated_probs(variant, records, s) for s in seasons])
    mask = np.isin(records["season"], list(seasons))
    outcomes = records["outcome"][mask]
    picked = probs[np.arange(len(outcomes)), outcomes]
    log_loss = -np.log(np.maximum(picked, 1e-12))
    cdf_probs = np.cumsum(probs, axis=1)[:, :2]
    cdf_outcome = np.zeros((len(outcomes), 2))
    cdf_outcome[outcomes == 0] = (1.0, 1.0)
    cdf_outcome[outcomes == 1] = (0.0, 1.0)
    rps = ((cdf_probs - cdf_outcome) ** 2).sum(axis=1) / 2.0
    season_col = records["season"][mask]
    promoted_col = records["promoted"][mask]
    return {
        "matches": int(mask.sum()),
        "log_loss": float(log_loss.mean()),
        "rps": float(rps.mean()),
        "per_season": {
            str(s): float(log_loss[season_col == s].mean()) for s in seasons
        },
        "promoted_matches_log_loss": float(log_loss[promoted_col].mean()),
        "log_loss_per_match": log_loss,
        "probs": probs,
        "mask": mask,
    }


def save_predictions(stage: str, all_records: dict[str, dict[str, np.ndarray]]) -> None:
    """Persist raw predictions for the stage."""
    arrays: dict[str, np.ndarray] = {}
    for name, records in all_records.items():
        for key, value in records.items():
            arrays[f"{name}::{key}"] = value
    np.savez_compressed(RESULTS / f"preds_{stage}.npz", **arrays)  # ty: ignore[invalid-argument-type]


def load_predictions(stage: str) -> dict[str, dict[str, np.ndarray]]:
    """Load persisted raw predictions for the stage."""
    data = np.load(RESULTS / f"preds_{stage}.npz")
    result: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        name, field = key.split("::")
        result.setdefault(name, {})[field] = data[key]
    return result


def merge_records(
    first: dict[str, dict[str, np.ndarray]],
    second: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, np.ndarray]]:
    """Concatenate two prediction sets per variant."""
    return {
        name: {
            field: np.concatenate([first[name][field], records[field]])
            for field in records
        }
        for name, records in second.items()
    }


def public(result: ScoreResult) -> dict[str, object]:
    """Strip arrays from a score dict for JSON output."""
    return {
        "matches": result["matches"],
        "log_loss": result["log_loss"],
        "rps": result["rps"],
        "per_season": result["per_season"],
        "promoted_matches_log_loss": result["promoted_matches_log_loss"],
    }


def run_dev(matches: list[Match], *, rescore_only: bool = False) -> None:
    """Generate development predictions, score, freeze the selection."""
    grid = variants()
    if rescore_only:
        all_records = load_predictions("dev")
    else:
        all_records = {}
        for variant in grid:
            print("generating", variant.name, flush=True)
            all_records[variant.name] = generate(matches, variant, range(2014, 2022))
        save_predictions("dev", all_records)
    results: dict[str, dict[str, object]] = {}
    dev_log_loss: dict[str, float] = {}
    for variant in grid:
        result = score(variant, all_records[variant.name], range(2017, 2022))
        dev_log_loss[variant.name] = result["log_loss"]
        excl = score(
            variant,
            all_records[variant.name],
            range(2017, 2020),
        )
        entry = public(result)
        entry["log_loss_excl_2020_2021"] = excl["log_loss"]
        results[variant.name] = entry
        print(variant.name, round(result["log_loss"], 4), round(result["rps"], 4))
    candidates = [v for v in grid if v.family not in ("base_rates", "table")]
    best = min(dev_log_loss[v.name] for v in candidates)
    eligible = [v for v in candidates if dev_log_loss[v.name] <= best + 0.002]
    selected = min(eligible, key=lambda v: v.simplicity())
    print("selected", selected.name, "best dev log loss", round(best, 4))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "dev.json").write_text(json.dumps(results, indent=2))
    selection = {"variant": asdict(selected), "dev_log_loss": results[selected.name]}
    if selected.family not in ("poisson", "dixon_coles"):
        records = all_records[selected.name]
        mask = np.isin(records["season"], list(range(2017, 2022)))
        slope, intercept = np.polyfit(records["diff"][mask], records["gd"][mask], 1)
        selection["sim_map"] = {
            "gd_slope": float(slope),
            "gd_intercept": float(intercept),
            "total_goals": float(records["total_goals"][mask].mean()),
        }
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2))


def run_test(matches: list[Match]) -> None:
    """Generate test predictions and score once, selection already frozen."""
    selection = json.loads((RESULTS / "selection.json").read_text())
    selected_name = selection["variant"]["name"]
    grid = variants()
    dev_records = load_predictions("dev")
    test_records = {}
    for variant in grid:
        print("generating", variant.name, flush=True)
        test_records[variant.name] = generate(matches, variant, range(2022, 2027))
    save_predictions("test", test_records)
    all_records = merge_records(dev_records, test_records)
    results: dict[str, dict[str, object]] = {}
    scored: dict[str, ScoreResult] = {}
    for variant in grid:
        result = score(variant, all_records[variant.name], range(2022, 2027))
        scored[variant.name] = result
        results[variant.name] = public(result)
        print(variant.name, round(result["log_loss"], 4), round(result["rps"], 4))
    # Cluster bootstrap of log-loss difference vs selected, descriptive.
    selected = scored[selected_name]
    records = all_records[selected_name]
    mask = selected["mask"]
    clusters = records["season"][mask] * 100 + records["round"][mask]
    unique = np.unique(clusters)
    rng = np.random.default_rng(0)
    for variant in grid:
        diff = (
            scored[variant.name]["log_loss_per_match"] - selected["log_loss_per_match"]
        )
        cluster_sums = np.array([diff[clusters == c].sum() for c in unique])
        cluster_sizes = np.array([(clusters == c).sum() for c in unique], dtype=float)
        draws = rng.integers(0, len(unique), size=(2000, len(unique)))
        means = cluster_sums[draws].sum(axis=1) / cluster_sizes[draws].sum(axis=1)
        results[variant.name]["log_loss_diff_vs_selected"] = float(diff.mean())
        results[variant.name]["diff_ci95"] = [
            float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)),
        ]
    probs = selected["probs"]
    outcomes = records["outcome"][mask]
    results[selected_name]["calibration"] = {
        "mean_predicted": probs.mean(axis=0).tolist(),
        "observed_frequency": [
            float((outcomes == outcome).mean()) for outcome in range(3)
        ],
    }
    (RESULTS / "test.json").write_text(json.dumps(results, indent=2))
    print("selected was", selected_name)


def main() -> None:
    """Entry point: dev or test stage."""
    expected_args = 2
    if len(sys.argv) != expected_args or sys.argv[1] not in (
        "dev",
        "dev-score",
        "test",
    ):
        print(__doc__)
        raise SystemExit(2)
    RESULTS.mkdir(exist_ok=True)
    matches = load_snapshot()
    if sys.argv[1] in ("dev", "dev-score"):
        run_dev(matches, rescore_only=sys.argv[1] == "dev-score")
    else:
        run_test(matches)


if __name__ == "__main__":
    main()
