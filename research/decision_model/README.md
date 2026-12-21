# Ranking with a decision model

Gemini Decision 2 compared anonymous teams two at a time, and math turned those judgments into ratings in points.
The experiment tied the free 2020 iterative algorithm in the backtest, so the algorithm went back to being the product and this folder keeps the experiment runnable.
The ranking it published covers 2026 through December 19, with Georgia (+29.8), Notre Dame (+29.4) and Wake Forest (+25.5) on top ([ranking.json](ranking.json)).

## What was tested

Each question shows two game logs from the same season and asks who would win tomorrow on a neutral field.
A log line reads `W3 H +14 | opp 8-4, +6.2`: week 3, at home, won by 14, against an opponent that went 8-4 with a +6.2 average margin in its other games.
Names, conferences, polls and third-party ratings stay out, and opponent context stays raw, since adjusting for schedule strength first would let an algorithm decide before the model looks.
The prompt is only a legend for the format; listing factors to weigh would plant our judgment inside its own.

Random rounds open the comparison graph as anchors, Swiss rounds then pair teams the current fit thinks are close, and every pair gets asked in both orders.
A probit fit (Thurstone-Mosteller) with sigma 15.5 points (Sides & Harvill, arXiv:2212.08116) turns the answers into ratings where zero is an average FBS team and a gap is a neutral-field spread.
One global position bias is fitted jointly and removed: about 2.3 points to whichever team got listed first, which is exactly why both orders get asked.
Home field (2.5 points in the backtest) is not in the rating, and intervals come from resampling pairs.

## The backtest: a tie

Rankings frozen after weeks 8 and 12 of 2024 and 2025, scored on every FBS game played after each cutoff ([backtest.json](backtest.json)).
Every method gets the same home field and probit link, and baselines that don't live in points get one nested scale parameter: ratings from four weeks before the cutoff, scale fitted on the weeks in between, then applied to the cutoff ratings.
An earlier version fitted that scale on the same games that produced the ratings, which sent every baseline into the future overconfident and manufactured a win for the model.
The table below is the honest one.

| Method | Games | Log loss | Brier | Accuracy | Margin MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision model | 1157 | 0.584 | 0.201 | 0.680 | 13.13 |
| Iterative (margin) | 1157 | 0.584 | 0.201 | 0.679 | **13.07** |
| Average margin | 1157 | 0.600 | 0.207 | 0.681 | 13.37 |
| Iterative (win/loss) | 1157 | 0.614 | 0.213 | 0.668 | 13.68 |

The pooled log loss difference against the iterative algorithm is 0.0006, with a bootstrap interval from -0.013 to +0.011, and the model takes two of the four cutoffs.
It does beat average margin by 0.016, an interval that stays clear of zero, though pooled counts cover a game once per cutoff that precedes it, so the games aren't all independent and every interval here runs a little tight.

A tie is still the interesting result: the iterative algorithm adjusts for schedule strength by construction, while the model lands in the same place reading raw game logs.
For the best forecast you'd run the free, instant 2020 algorithm, which is what the product now does.

## Against the selection committee

The committee is not ground truth: it ranks resume and deservingness, this index ranks predictive strength, so there are two questions and neither stands in for the other ([committee.json](committee.json)).

**Where do we disagree?** Each ranking uses only games played before a specific committee release, and everyone below the published top 25 is censored rather than tied for 26th.

| Season | Games through | Top 25 overlap | Spearman | Mean displacement | Playoff field in our top 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 | week 12 | 21/25 | 0.78 | 8.2 | |
| 2024 | week 15 (final) | 19/25 | 0.87 | 6.3 | 9/12 |
| 2025 | week 12 | 17/25 | 0.82 | 9.5 | |
| 2025 | week 15 (final) | 21/25 | 0.72 | 7.3 | 8/12 |
| 2026 | week 14 (final) | 18/25 | 0.84 | 6.7 | 9/12 |

The disagreements have a shape.
The index is consistently colder than the committee on power-conference teams with good records and thin margins, like Houston (committee 21st, index 61st in the 2025 final), Missouri and Illinois in 2024, and Kentucky in 2026.
It's warmer on teams that ran up margins outside the committee's view, like South Florida and James Madison in 2025 and New Mexico in 2026.
Some of that is the point of ranking strength instead of resume, and some is probably the model overcrediting margins against soft schedules.

**Who reads the future better?** The committee gives an order and no probabilities, so the common ground is ordering accuracy in games played after the release, finished seasons only.

| Games after the release | n | Decision model | Committee | Iterative |
| --- | ---: | ---: | ---: | ---: |
| Both teams ranked by the committee | 76 | 0.70 | 0.58 | 0.66 |
| At least one ranked | 174 | 0.74 | 0.68 | 0.71 |

The index is ahead in both cuts, but 76 games can't separate three methods cleanly and 174 with overlapping cutoffs isn't much better.
The ranking isn't obviously worse than the committee at reading the future; that doesn't crown a winner.

## Two cheaper questions

Refitting random subsets of the final graph, degree 12 already correlates 0.998 with the full degree 20, with a rating error around 1.1 points, and degree 6 still correlates 0.980 at about 2.9 points.
The backtest uses degree 12 and the published ranking degree 20, which is comfortable rather than necessary.

Showing team names didn't help either.
At the 2025 week 12 cutoff, with the same seed and random rounds (Swiss rounds follow each fit, so only 507 of 816 pairs end up shared), names scored 0.521 log loss against 0.517 without them, on 183 later games.
That's one cutoff, so it proves little on its own, but reputation clearly isn't the missing signal by November.

## Limits

- Anonymous means no talent or reputation prior, which costs the most early in a season.
- Strength is one number, so matchup effects vanish. Fit residuals ran about 0.06 in probability, order inconsistency about 0.11.
- Sigma and home field are fixed for everyone, so a team that plays unusually tight games gets no credit for it.
- FBS against FBS only, throughout this experiment. Its record column won't match an official record that includes FCS opponents, unlike the product, which uses FCS games now.
- Training contamination, and it only helps the model. The backtest runs 2024 and 2025 seasons through a 2026 model, and an exact log of weeks, venues and margins is a fingerprint even without names, so read a tie as an upper bound on the model. Only future seasons settle this.
- A weak prior compresses the extremes. Georgia at +29.8 is what the graph supports, not necessarily what the model implied pair by pair.

## Regenerating

```bash
uv run --group research python -m research.decision_model.evaluate ranking --csv data/cfb_schedules_2026.csv.gz
uv run --group research python -m research.decision_model.evaluate backtest --data-dir data
uv run --group research python -m research.decision_model.evaluate committee --data-dir data
```

Answers cache in `.cache/` by model, pair, direction, cutoff and prompt hash, so a rerun over the committed cuts needs no API key and makes no request, on a machine that has that cache. The cache stays out of git, so a fresh clone has to ask the model again.
New cuts need `OPENROUTER_API_KEY` (Gemini on the free AI Studio tier), and `ranking --season 2026` fetches from CFBD with `CFBD_KEY` instead of a local CSV.
A full ranking is about 2,800 questions and 1.4M tokens: free, but slow, since 50k tokens per minute binds. The client paces against a rolling minute and aborts if a response comes back outside the BYOK tier.
Don't edit the prompt wording in `model.py`, since its hash is part of every cache key.
One cosmetic difference on regeneration: the backtest now pools cuts in calendar order, so its bootstrap interval moves in the third decimal against the committed artifact while every metric stays put.

The CSVs come from the SportsDataverse releases on GitHub: `gh release download cfb_schedules -R sportsdataverse/sportsdataverse-data -p 'cfb_schedules_2026.csv.gz'`, and `cfb_poll_analytics` the same way for committee ranks.
Everything here uses SportsDataverse data (CC-BY, upstream College Football Data and ESPN): `cfb_schedules` for games and playoff seeds, `cfb_poll_analytics` for committee rankings.
Committee ranks are small public facts, so they live in this folder with this citation.
Raw game data and the answer cache stay out of git, since CFBD terms forbid redistributing raw data; only derived artifacts go in.
