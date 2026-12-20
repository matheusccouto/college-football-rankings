# College Football Rankings

An unbiased ranker from 2020. No poll, rating or team name enters, only game results.

The published ranking covers 2026 through December 19, with Georgia (+24.3), Notre Dame (+21.7) and Wake Forest (+18.9) on top.

## How it works

Every team starts near 0.5. Each round, beating a strong opponent earns more than beating a weak one, and losing to a weak one costs more; values renormalize to 0-1 and repeat until nothing moves. Schedule strength falls out of the equilibrium instead of arriving as an input.

The page shows that power in points. The scale comes from ratings four weeks earlier, scored on the weeks in between, so it never fits games the ratings already saw. Zero is an average FBS team, and the gap between two teams is their neutral-field spread. Records count FBS games alone, so they won't match official records that include FCS opponents.

In 2026 we tested whether Gemini Decision 2, judging anonymous teams pairwise, could beat this. It tied, 0.584 log loss against 0.584 over 1,157 backtested games, and the algorithm is free and instant. That experiment and its evidence live in [`research/`](research/), where future attempts go too.

## Regenerating

```bash
uv sync
export CFBD_KEY=...  # free key from collegefootballdata.com/key
uv run python -m college_football_rankings.rankings --season 2026
uv run streamlit run src/college_football_rankings/app.py
```

Without a key, `--csv` takes a local SportsDataverse schedules CSV: `gh release download cfb_schedules -R sportsdataverse/sportsdataverse-data -p 'cfb_schedules_2026.csv.gz'`. The app reads the committed `artifacts/ranking.json`, so serving it needs no secrets.

Raw game data stays out of git, since CFBD terms forbid redistributing it. The current ranking uses SportsDataverse data (CC-BY, upstream College Football Data and ESPN).

## Checks

```bash
uv run ruff format --check && uv run ruff check && uv run ty check && uv run pytest
```
