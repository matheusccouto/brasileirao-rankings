# AGENTS.md

## Verification

Run before finishing any change:

```bash
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

Run the app locally: `uv run streamlit run src/brasileirao_rankings/app.py`

## Rules

- Do not weaken `ruff` or `ty` rules in `pyproject.toml` or add `# noqa` / `# type: ignore` suppressions without a specific reason.
- Test Streamlit UI behavior in-process via `streamlit.testing.v1.AppTest` (`AppTest.from_file` resolves relative paths from the test file, not CWD).
- Keep relative asset paths relative to the repository root (Streamlit Community Cloud always runs from repo root).
- The benchmark protocol in BENCHMARK.md is predeclared. Do not change grids, splits, or selection after seeing results without recording it there.

## Docs

- Streamlit: https://docs.streamlit.io/llms.txt
- uv: https://docs.astral.sh/uv/llms.txt
- ruff: https://docs.astral.sh/ruff/llms.txt
- ty: https://docs.astral.sh/ty/llms.txt
- pytest: https://docs.pytest.org/en/stable/_sources/index.rst.txt
- GitHub Actions: https://docs.github.com/api/article/body?pathname=/en/actions/
