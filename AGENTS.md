# AGENTS.md

## Verification

Run before finishing any change:

```bash
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

Run the app locally: `uv run streamlit run src/college_football_rankings/app.py`

## Rules

- Do not weaken `ruff` or `ty` rules in `pyproject.toml` or add `# noqa` / `# type: ignore` suppressions without a specific reason.
- Test Streamlit UI behavior in-process via `streamlit.testing.v1.AppTest` (`AppTest.from_file` resolves relative paths from the test file, not CWD).
- Keep relative asset paths relative to the repository root (Streamlit Community Cloud always runs from repo root).
- The app reads a committed JSON artifact and never calls an API on page load. Generation lives in `rankings.py`'s CLI.
- The product is the 2020 iterative algorithm. Attempts to beat it live in `research/`, one self-contained subfolder each, under the same ruff and ty as the product; shared data and scoring come from `college_football_rankings.rankings`.
- Never commit raw game data or the decision response cache. CFBD terms forbid redistributing raw data; derived artifacts are fine.
- In research, models judge anonymous teams. Names, conferences, polls, betting lines and third-party ratings stay out of the prompt, and schedule-strength adjustment stays out of the state: aggregation of facts is bookkeeping, judging what a result is worth is the model's job.

## Docs

- Streamlit: https://docs.streamlit.io/llms.txt
- uv: https://docs.astral.sh/uv/llms.txt
- ruff: https://docs.astral.sh/ruff/llms.txt
- ty: https://docs.astral.sh/ty/llms.txt
- pytest: https://docs.pytest.org/en/stable/_sources/index.rst.txt
- GitHub Actions: https://docs.github.com/api/article/body?pathname=/en/actions/
- College Football Data API: https://api.collegefootballdata.com/
- OpenRouter decisions API: https://openrouter.ai/docs
