# Benchmark protocol

Declared before any algorithm was run on this data. Changes after seeing
results must be recorded here with the reason, and any result produced
under a changed protocol must say so.

## Question

Which simple model best predicts Brasileirão Série A match outcomes
(home win / draw / away win) out of sample, and is it better than the
table itself?

## Data

- Snapshot in `data/matches.csv`: Série A and Série B results, 2013-2026,
  from BrazilianFootball/Data (CC BY 4.0), built by
  `scripts/build_snapshot.py`. See `data/README.md`.
- Models train on Série A + Série B together (one graph, division offset),
  so promoted teams carry a rating. Evaluation is Série A only.
- No xG, no odds, no squad or market data. Scores and fixtures only.

## Rolling origin

- For each Série A season and each round `r` from 1 to 38, fit on matches
  played before the first match date of round `r`, then predict round
  `r`. The cutoff is by date, not round number, because postponed
  matches from earlier rounds are sometimes played months later; their
  results must not enter fits for rounds that started before they were
  played.
- Seasons 2014-2016 predictions exist only to warm up the probability
  mapping (below). They are not scored.

## Splits

- Development: seasons 2017-2021. All hyperparameter choices happen here.
- Test: seasons 2022-2026. Evaluated exactly once, after the product
  model is frozen from development results. The full variant table on
  test is reported for transparency; it does not re-open selection.

## Probability mapping for rating models

Rating models (table, Elo, goal-difference ridge) output a rating
difference including home advantage. An ordered logit with three
parameters (scale, two cutpoints) maps difference to 1X2 probabilities.
Poisson-family models output probabilities directly and get a one
parameter temperature calibration instead, so every family has a
supervised calibration layer. For a season `s`, calibration is fit only
on rolling predictions from the three seasons before `s`.

## Variants

Yardsticks:

- `base_rates`: 1X2 frequencies over all earlier Série A matches.
- `table`: points per game difference in the current season so far.
  Before a team has played, its previous-season points per game is
  used, minus 0.6 if that was in Série B.
- `elo`: sequential Elo over A+B, initial rating 1500 for every team
  (promoted teams carry their Série B rating), home advantage 80
  points, margin multiplier 1 for a draw or one goal, 1.5 for two
  goals, (11 + margin) / 8 for three or more.

Candidates, each with the declared grid:

- Elo: K in {10, 20, 30}, season regression in {0, 0.3}.
- Goal-difference ridge on the match graph: penalty in {2, 10},
  time-decay half-life in {none, 270 days}, prior in {none, previous}.
- Poisson attack/defense ridge: penalty in {2, 10},
  half-life in {none, 270 days}, prior in {none, previous}.
- Dixon-Coles: each Poisson configuration plus the low-score correction
  parameter fit in-sample at each cutoff, so the family enters the grid
  on the same footing as the others.

"Prior: previous" centers the ridge penalty on team parameters fit on
the two seasons before the current one, shrunk by 0.7. Promoted teams
get their Série B parameters through the joint graph; no extra discount
beyond the division offset. This is a variant, not an assumption: the
no-prior arm is in the grid for every family.

## Metrics

- Primary: mean log loss of 1X2 probabilities.
- Secondary: ranked probability score (RPS) and mean predicted vs
  observed frequency per outcome class on the test set.
- Reported breakdowns: log loss per season, development log loss
  excluding the empty-stadium seasons 2020-2021, and log loss on
  matches involving a promoted team. These are descriptive; selection
  uses the headline development number.
- Uncertainty: paired cluster bootstrap over season-round clusters
  (2000 resamples, seed 0) for log-loss differences against the selected
  model on test. Descriptive only: clusters are not independent, so no
  significance claims are made from it.

## Selection rule

Lowest development log loss among candidate families (Elo,
goal-difference ridge, Poisson, Dixon-Coles) wins. Yardsticks are
references, not candidates: if a yardstick beats every candidate, that
negative result is reported in the README and the best candidate still
ships, labeled as not beating the yardstick. If a simpler candidate is
within 0.002 log loss of the best, the simpler one is selected.
Simplicity is a total order: family (Elo, then goal-difference ridge,
then Poisson, then Dixon-Coles), then no prior before prior, no decay
before decay, larger penalty before smaller, larger K before smaller,
regression before no regression. If the best configuration sits at a
grid edge, that is reported as a limitation; the grid is not extended
after seeing development results.

## Simulation

Season probabilities come from Monte Carlo simulation of the remaining
fixtures (20000 simulations, seed 0) with Poisson scorelines. If the
selected model is Poisson-family, its lambdas are used directly. If it
is a rating model, expected goal difference is a linear map of rating
difference fit on development predictions, with a fixed total-goals
level fit the same way. Table tiebreakers: points, wins, goal
difference, goals for; remaining ties broken at random (head-to-head
and cards are not modeled). Zones: champion (1st), Libertadores
(1st-6th, including qualifying rounds), Sul-Americana (7th-12th),
relegation (17th-20th). Cup-winner spots are ignored, which shifts the
Libertadores and Sul-Americana bands in reality. Zone probabilities
are a product layer and are not validated by this benchmark; the app
labels them as such.

## Reproducing

```bash
uv run python scripts/benchmark.py dev    # writes results/dev.json, freezes selection
uv run python scripts/benchmark.py test   # writes results/test.json, once
```

Both run offline from the committed snapshot.

## Fixed choices and their provenance

These numbers were fixed before running anything; several are round
guesses, declared here so they cannot be tuned after the fact.

- Ridge penalty is scaled by effective weighted match count / 380, so
  regularization strength per season stays constant as the training
  window expands. The penalty also identifies the Poisson model:
  attack and defense parameters are shrunk toward the prior center
  (or zero), with no separate sum constraint.
- Division handling: Poisson has one extra scoring-level parameter for
  Série B; goal-difference ridge has one extra home-advantage
  parameter for Série B; Elo has no division offset. The table
  yardstick uses Série B only through the promoted-team adjustment
  above.
- The prior arm deliberately reuses recent data: penalty center from a
  fit on the two previous seasons, shrunk by 0.7, while those seasons
  also remain in training. It is a shrinkage-toward-recent-form arm,
  not an independent prior. 0.7 and the 270-day half-life are round
  predeclared guesses.
- Test seasons already happened and are known to whoever designed the
  grids. This is a procedural holdout: family and hyperparameters are
  frozen from development, while ratings and calibration keep updating
  by the declared rule. It is not a pristine untouched test.
- Snapshot audit: 380 Série A matches per season except 2016 (379; the
  Chapecoense match cancelled after the plane crash), Série B 379 in
  2014/2019/2020 and 384 in 2026 (promotion playoffs). No duplicate
  fixtures. Walkover scores, if any, are kept as recorded.

## Corrections

- 2026-12-26, before the test stage was run: the ordered-logit
  calibration optimizer failed on Elo-scale rating differences
  (overflow, implausible log losses for two Elo variants). Differences
  are now standardized inside the calibration fit, which changes
  nothing about the protocol. Development was rescored from the same
  saved predictions (`benchmark.py dev-score`); no predictions were
  regenerated and the test seasons had not been generated yet.
