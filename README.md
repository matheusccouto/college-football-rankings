# College Football Rankings

An unbiased ranker. Gemini Decision 2 compares anonymous teams two at a time, and math turns those judgments into ratings in points. The app reads a committed artifact, so a page load never calls a paid API.

The published ranking covers 2026 through December 19, with Georgia (+29.8), Notre Dame (+29.4) and Wake Forest (+25.5) on top.

## How it works

Each question shows two game logs from the same season and asks who would win tomorrow on a neutral field. A log line reads `W3 H +14 | opp 8-4, +6.2`: week 3, at home, won by 14, against an opponent that went 8-4 with a +6.2 average margin in its other games. Names, conferences, polls, betting lines and third-party ratings stay out. A name carries a reputation prior, and feeding someone else's rating would just distill it.

The boundary matters here. Counting records and averaging margins is bookkeeping. Adjusting for schedule strength before the model looks would let an algorithm decide first, so opponent context stays raw and the model judges what each result is worth. The prompt itself is only a legend for the format. Calibration is what a decision model sells, and listing factors to weigh would plant our judgment inside its own.

Random rounds open the comparison graph and stay as long-distance anchors. Swiss rounds follow, pairing teams the current fit thinks are close. Every pair gets asked in both orders, because position bias is large in LLM judges. A probit fit (Thurstone-Mosteller) with sigma 15.5 points, the empirical spread of college football margins given the spread (Sides & Harvill, arXiv:2212.08116), turns the answers into ratings. One global position bias is fitted jointly and removed. It was worth about 2.3 points to whichever team got listed first, which is exactly why both orders get asked.

## Reading the Power Index

Zero is an average FBS team. A team at +14 should beat an average team by about 14 on a neutral field, and the gap between two teams is their neutral-field spread. Home field, worth 2.5 points in the backtest, is not in the rating. Intervals come from resampling pairs, so they show how much the comparison graph itself pins a team down.

## Does it predict anything?

Rankings frozen after weeks 8 and 12 of 2024 and 2025, scored on every FBS game played after each cutoff. Every method gets the same home field and the same probit link. Baselines that don't live in points get one scale parameter, and that scale is nested: ratings from four weeks before the cutoff, scale fitted on the weeks in between, then applied to the cutoff ratings. Fitting it on the same games that produced the ratings would send every baseline into the future overconfident, which an earlier version of this backtest did. The table below is the honest one.

| Method | Games | Log loss | Brier | Accuracy | Margin MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision model | 1157 | 0.584 | 0.201 | 0.680 | 13.13 |
| Iterative (margin) | 1157 | 0.584 | 0.201 | 0.679 | **13.07** |
| Average margin | 1157 | 0.600 | 0.207 | 0.681 | 13.37 |
| Iterative (win/loss) | 1157 | 0.614 | 0.213 | 0.668 | 13.68 |

That's a tie with the iterative algorithm, not a win. The pooled log loss difference is 0.0006, with a bootstrap interval from -0.013 to +0.011, and the model takes two of the four cutoffs. It does beat average margin by 0.016, an interval that stays clear of zero, though pooled counts cover a game once per cutoff that precedes it, so the games aren't all independent and every interval here runs a little tight.

A tie is still the interesting result. The iterative algorithm adjusts for schedule strength by construction; the model never sees a name, a conference or an adjusted number, and it lands in the same place by reading raw game logs. If you wanted the best forecast you'd run the 2020 algorithm, since it's free and instant. What the model shows is how much schedule judgment is already in the judge.

## What about the selection committee?

The committee is not ground truth. It ranks resume and deservingness, this index ranks predictive strength, and disagreeing with it is not an error by definition. So there are two questions, and neither stands in for the other.

**Where do we disagree?** Each ranking below uses only games played before a specific committee release. The committee publishes a top 25 and nothing else, so everyone below it is censored rather than tied for 26th.

| Season | Games through | Top 25 overlap | Spearman | Mean displacement | Playoff field in our top 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 | week 12 | 21/25 | 0.78 | 8.2 | |
| 2024 | week 15 (final) | 19/25 | 0.87 | 6.3 | 9/12 |
| 2025 | week 12 | 17/25 | 0.82 | 9.5 | |
| 2025 | week 15 (final) | 21/25 | 0.72 | 7.3 | 8/12 |
| 2026 | week 14 (final) | 18/25 | 0.84 | 6.7 | 9/12 |

The disagreements have a shape. The index is consistently colder than the committee on power-conference teams with good records and thin margins, like Houston (committee 21st, index 61st in the 2025 final), Missouri and Illinois in 2024, and Kentucky in 2026. It's warmer on teams that ran up margins outside the committee's view, like South Florida and James Madison in 2025 and New Mexico in 2026. Some of that is the point of ranking strength instead of resume. Some of it is probably the model overcrediting margins against soft schedules, since opponent context stays raw on purpose.

**Who reads the future better?** The committee gives an order and no probabilities, so log loss against it would mean inventing a conversion. The common ground is ordering accuracy: in games played after the release, how often did the better-ranked team win? Finished seasons only.

| Games after the release | n | Decision model | Committee | Iterative |
| --- | ---: | ---: | ---: | ---: |
| Both teams ranked by the committee | 76 | 0.70 | 0.58 | 0.66 |
| At least one ranked | 174 | 0.74 | 0.68 | 0.71 |

The index is ahead in both cuts, and the committee does worst exactly where you'd expect, in postseason games between ranked teams. But 76 games can't separate three methods cleanly, and 174 with overlapping cutoffs isn't much better. This says the ranking isn't obviously worse than the committee at reading the future. It doesn't crown a winner.

## How many comparisons does this need?

Refitting random subsets of the final graph: degree 12 already correlates 0.998 with the full degree 20, with a rating error around 1.1 points. Degree 6 still correlates 0.980, at about 2.9 points of error. The backtest uses degree 12 and the published ranking degree 20, which is comfortable rather than necessary.

Showing team names didn't help either. At the 2025 week 12 cutoff, with the same seed and the same random rounds (Swiss rounds follow each fit, so only 507 of 816 pairs end up shared), names scored 0.521 log loss against 0.517 without them, on 183 later games. That's one cutoff, so it proves little on its own, but reputation clearly isn't the missing signal by November.

## Limits

- Anonymous means no talent or reputation prior. That costs the most early in a season, when game logs are thin.
- Strength is one number, so matchup effects vanish. Intransitivity in the raw answers gets reported rather than hidden; it ran about 0.06 in probability.
- Sigma and home field are fixed for everyone. A team that plays unusually tight games gets no credit for it.
- FBS against FBS only, in the state, the baselines and the evaluation. The record column counts those games alone, so it won't match an official record that includes FCS opponents.
- Training contamination, and it only helps the model. The backtest runs 2024 and 2025 seasons through a 2026 model, and an exact log of weeks, venues and margins is a fingerprint even without names. The model may recognize seasons it's supposed to be forecasting. The baselines and the committee get no such help, so read a tie here as an upper bound on the model, not a clean measurement. Only future seasons settle this.
- A weak prior pulls ratings toward zero, so the extremes of the Power Index are compressed. Georgia at +29.8 is what the graph supports, not necessarily what the model implied pair by pair.

## Regenerating

```bash
uv sync
export OPENROUTER_API_KEY=...        # decisions API, Gemini on the free AI Studio tier
export CFBD_KEY=...                  # free key from collegefootballdata.com/key
uv run python -m college_football_rankings.generate --season 2026
uv run streamlit run src/college_football_rankings/app.py
```

Without a CFBD key, point `--csv` at a local schedules CSV instead. Those come from the SportsDataverse releases on GitHub: `gh release download cfb_schedules -R sportsdataverse/sportsdataverse-data -p 'cfb_schedules_2026.csv.gz'`, and `cfb_poll_analytics` the same way for committee ranks. Answers cache in `.cache/` by model, pair, direction, cutoff and prompt hash, so a rerun resumes instead of repaying. A full ranking is about 2,800 questions and 1.4M tokens, which costs nothing on the free tier and takes a while anyway, since 50k tokens per minute is the binding limit. The client paces against a rolling minute and aborts if a response ever comes back outside the BYOK tier.

```bash
uv run python -m college_football_rankings.backtest --data-dir data
uv run python -m college_football_rankings.backtest --combine .cache/backtest-*.json
uv run python -m college_football_rankings.committee --data-dir data
```

## Data and credit

The backtest, the committee comparison and the published 2026 ranking use SportsDataverse data (CC-BY, upstream College Football Data and ESPN): `cfb_schedules` for games and playoff seeds, `cfb_poll_analytics` for committee rankings. Committee ranks are small public facts, so they live in `artifacts/` with this citation. Raw game data and the answer cache stay out of git, since CFBD terms forbid redistributing raw data; only derived artifacts go in.

The original iterative algorithm from 2020 still lives in `iterative.py` as a baseline and a comparison column. The old polls app didn't survive, because without a CFBD key there are no polls to show and pretending otherwise seemed worse.

## Checks

```bash
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```
