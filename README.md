# brasileirao-rankings

Transparent Brasileirão team ratings and season probabilities: who is
actually strong, versus who the table says is strong.

The rating is a goal-difference ridge regression over the graph of all
Série A + Série B matches, with a 270-day time decay and no prior. It
was not chosen by taste: [BENCHMARK.md](BENCHMARK.md) declares the
protocol before any results, and the model was selected on 2017-2021
development seasons against Elo, Poisson attack/defense, Dixon-Coles,
the table itself, and base rates, then evaluated once on 2022-2026.

## Results

Log loss of 1X2 match probabilities, rolling origin, lower is better.
Development 2017-2021 (1900 matches), test 2022-2026 (1900 matches).

| Model | Dev | Test |
| --- | ---: | ---: |
| Base rates | 1.0586 | 1.0567 |
| Table (points per game) | 1.0475 | 1.0401 |
| Elo, best variant | 1.0287 | 1.0179 |
| Goal-difference ridge (selected) | 1.0250 | 1.0187 |
| Poisson attack/defense, best variant | 1.0232 | 1.0178 |
| Dixon-Coles, best variant | 1.0231 | 1.0183 |

The selected model is not the development winner. The predeclared rule
picks the simplest model within 0.002 log loss of the best, and the
ridge graph is simpler than Poisson attack/defense. A previous-season
prior did not help any family on development. On test the selected
model beats the table by 0.021 log loss and base rates by 0.038, and
sits within 0.001 of the best test variant, which the protocol does
not allow switching to.

Two honest caveats. The winning configurations sit at the edge of the
declared grid (smallest penalty, the only decay offered), so the
optimum may lie outside it; the protocol forbids extending the grid
after seeing development results. And the selection margin was thin:
the selected model was 0.0018 behind the development best, just inside
the 0.002 simplicity band. Time decay was the dominant effect in
development, larger than the difference between model families; the
previous-season prior added nothing once decay was present. Full
variant tables, per-season
breakdowns, and calibration are in `results/dev.json` and
`results/test.json`.

## Run

```bash
uv sync
uv run streamlit run src/brasileirao_rankings/app.py
```

Checks:

```bash
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

Benchmark, offline from the committed snapshot:

```bash
uv run python scripts/benchmark.py dev
uv run python scripts/benchmark.py test
```

## Data

History is a committed snapshot of Série A + Série B results,
2013-2026, from [BrazilianFootball/Data](https://github.com/BrazilianFootball/Data)
(CC BY 4.0, compiled from official CBF match sheets). See
[data/README.md](data/README.md).

For the current season, set `FOOTBALL_DATA_API_KEY` in Streamlit
secrets to merge live results and fixtures from the
[football-data.org](https://www.football-data.org/) API (free tier).
Without a key the app runs on the snapshot and shows its date. Raw API
responses are never committed.

Zone probabilities (champion, Libertadores, Sul-Americana, relegation)
come from Monte Carlo simulation of the remaining fixtures. League
Libertadores spots are six until 2025 and five from 2026, when the Copa
do Brasil runner-up took the sixth. Pass-downs from cup and continental
champions are modeled only for 2026, curated by hand; other seasons use
the base league spots, and zone probabilities are not validated by the
benchmark.

## Deploying to Streamlit Community Cloud

- Repository: `matheusccouto/brasileirao-rankings`, branch `main`.
- Main file path: `src/brasileirao_rankings/app.py`.
- `uv.lock` is committed; Community Cloud installs with `uv`.
- Optional secret: `FOOTBALL_DATA_API_KEY` in App settings → Secrets.

## License

MIT. Match data under CC BY 4.0 as described above.
