# Ranking with TabPFN-4

TabPFN-4 finished ahead of the 2020 iterative algorithm in all four backtest cutoffs, without ever seeing a rating.
The gap is not clear of noise once repeated games are clustered, half of it is the baseline's noisy in-season scale, and a plain logistic regression on the same features ties it, so the gain belongs to supervised training on past seasons rather than to TabPFN itself.

## What was tested

The model trains in context on real games from seasons before the one being ranked, starting in 2014.
Each training row describes both teams using only games played before that week, and its label says whether the first team won.
A ranking then asks about neutral-field pairs at a cutoff, 24 round-robin rounds in both orders, and the shared probit bookkeeping turns those probabilities into ratings in points.
That last step matches the decision model experiment on purpose, so the two differ in who judges and in nothing else.

The boundary that matters is what enters the matrix.
Raw facts do: records, margins, points for and against, recent form, margin spread, and the unadjusted records and margins of opponents in their other games.
Judgment does not.
There is no iterative rating here, no Elo, no Massey rating and no schedule-strength adjustment under another name, because the model was competing with the algorithm that then made that adjustment in the product.
Names, conferences, polls, betting lines and committee ranks stay out too.

A richer matrix with conditional margins and opponent scoring did not help on a 2023 validation cutoff, so the simpler 18 columns stayed and the test cuts ran once.

## The backtest: ahead, not clear

Rankings frozen after weeks 8 and 12 of 2024 and 2025, scored on every FBS game after each cutoff, with nested baseline scales exactly as in [decision_model](../decision_model/README.md) ([backtest.json](backtest.json)).

| Method | Games | Log loss | Brier | Accuracy | Margin MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TabPFN-4** | 1157 | **0.576** | **0.197** | 0.687 | 12.89 |
| Logistic regression, same features | 1157 | 0.576 | 0.198 | **0.690** | **12.89** |
| Iterative, scale from past seasons | 1157 | 0.581 | 0.200 | 0.681 | 12.97 |
| Decision model | 1157 | 0.584 | 0.201 | 0.680 | 13.13 |
| Iterative (margin) | 1157 | 0.585 | 0.201 | 0.679 | 13.07 |
| Average margin | 1157 | 0.600 | 0.207 | 0.681 | 13.37 |
| Iterative (win/loss) | 1157 | 0.614 | 0.213 | 0.668 | 13.68 |

Against the iterative algorithm as the product scales it today, the pooled difference is -0.0085 log loss and TabPFN takes every cutoff: -0.0147, -0.0063, -0.0061 and -0.0025.
That sounds settled until you cluster the bootstrap by game, since the 1,157 rows cover 789 unique games and the week 12 games are a subset of week 8.
Then the interval is -0.0175 to +0.0002, and each cutoff on its own covers zero too.
Half the gap is calibration rather than ranking: give the iterative algorithm the same past seasons to fit one scalar, instead of four noisy in-season weeks, and it improves to 0.581, wins the 2025 week 8 cutoff, and the difference falls to -0.0047 with an interval of -0.0155 to +0.0050.
The cheapest fix in this repo is probably that scale, not a new model.
A plain logistic regression on the identical rows and queries scores 0.5763 against 0.5761, a difference of -0.0003, so an API dependency buys almost nothing over a local model.
Against the Gemini the difference is -0.0079 with a clustered interval from -0.0181 to +0.0026, and the systems differ in training, state and graph size, so that is a lead in the point estimate and no more.

The edge is largest in week 8 and shrinks by week 12.
That makes sense: the iterative algorithm needs the schedule to fill in before its equilibrium means much, while TabPFN arrives knowing what ten earlier seasons of raw margins and soft schedules were worth.
Its answers are also far more coherent than the decision model's, with probit residuals around 0.013 in probability and a position bias under 0.3 points, against roughly 0.06 and 2.3 points.

## Against the selection committee, and the playoff

The committee ranks resume and this ranks strength, so agreement and future accuracy stay separate ([committee.json](committee.json)).
Top 25 overlap runs 17 to 21 across five releases, mean displacement 7.0 to 9.2 places, and 7 to 9 of each playoff field sit in our top 12.
The disagreements look like the decision model's: cold on Illinois, Missouri, Houston and Kentucky, whose records run ahead of their margins.

| Games after the release | n | TabPFN | Iterative | Committee |
| --- | ---: | ---: | ---: | ---: |
| Both teams ranked by the committee | 76 | 0.67 | 0.66 | 0.58 |
| At least one ranked | 174 | 0.72 | 0.71 | 0.68 |
| Playoff games, final ranking | 22 | 16/22 | 14/22 | 11/22 |

The playoff row is the qualitative check, and 22 games cannot crown anyone.
Those games already sit inside the backtest, TabPFN and the iterative algorithm disagree on only two of them, and in log loss the playoff is a technical tie, so read 16 against 14 as color rather than evidence.
The committee at 11/22 is the one defensible reading there.
Still, the shape is satisfying: the model had Notre Dame and Ohio State first and second before the 2024 playoff and they met in the final, and it had Indiana first in 2025, where Indiana won it.
It also put James Madison ninth in 2025, which the committee had 24th and Oregon then beat by 17.
Raw margins against a soft schedule still buy more here than they should.

## Limits and choices worth arguing with

- Training rows are real games with a home team, while ranking queries are neutral. The matrix carries a neutral flag and about 8% of training games are neutral, mostly postseason, so the model does extrapolate a little. The alternative, training only on neutral games, would throw away almost all the data.
- Opponent records and margins are raw aggregates, but a strict reader could call any opponent context the first step of schedule adjustment. We kept it because the decision model saw the same facts in its game logs, and the gain plainly lives in those columns: without them the logistic control falls below the iterative algorithm. No rating enters the matrix, and the raw opponent context does.
- 2020 stays in the training seasons despite its broken schedule. Dropping it is defensible; we did not test both ways, because picking the better one on the test cuts would have been selection.
- Contamination is much smaller than with an LLM, since TabPFN did not read the internet, but its pretraining is not ours to inspect.
- Strength is one number, sigma and home field are fixed, and FBS against FBS only, throughout this experiment.

## Regenerating

```bash
uv run --group research python -m research.tabpfn.evaluate backtest --data-dir data
uv run --group research python -m research.tabpfn.evaluate committee --data-dir data
```

Probabilities cache in `.cache/tabpfn/` by cutoff, so a rerun over the committed cuts needs no key, on a machine that has that cache; it stays out of git, so a fresh clone pays for the calls again. The client now pins `model_path="v4_default"`, because the committed runs took the server default of their day and a rerun should not quietly change models.
New cuts need `TABPFN_TOKEN`.
Each cut is roughly 5,300 to 6,500 training rows plus about 3,300 queries over 18 columns, around 160k cells, so the whole experiment fits comfortably in a daily budget.
Schedules come from SportsDataverse (CC-BY), 2014 onward: `gh release download cfb_schedules -R sportsdataverse/sportsdataverse-data -p 'cfb_schedules_2014.csv.gz'`.
Raw data and the cache stay out of git.
