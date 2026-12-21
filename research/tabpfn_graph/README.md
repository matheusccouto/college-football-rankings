# Beating the graph with TabPFN, attempted twice

The question was whether any way of using TabPFN beats the best solution in this repo, the ridge over one FBS and FCS graph from [ranking_strategies](../ranking_strategies/README.md).
So far the answer is no, but one of the two attempts is a real discovery anyway.
Given nothing but games with anonymous team IDs, TabPFN resolves the schedule graph in context and lands in a technical tie with the hand-tuned ridge on the development cuts, 0.5365 against 0.5352, with no rating upstream and none of the graph's constants.
A tie is not a win, though, and the clustered interval covers zero comfortably.
The hybrid, which asks TabPFN to correct the graph's residuals, supports no headline at all, because plain numpy ridge on the identical rows does better.
Confirmation and the test have not run, because the monthly Prior Labs limit stopped the round in the middle, so both designs sit frozen here with the January commands ready at the end.

## Protocol, declared before exploring

Development is weeks 8 and 12 of 2018, 2019 and 2021, six cuts and 1,484 cut-game rows.
Confirmation on 2022/23 and the test on 2024/25 were declared up front, and this experiment's frozen designs have not run on either, local controls included, since the API returned HTTP 429 on the 5M monthly limit partway through December.
Those seasons are not virgin in this repo, though, and the January numbers should be read that way: the graph's constants were selected on 2018-2023 cuts, ranking_strategies already tested 2024/25 once, and kumo_efficiency later used 2018-2023 as its confirmation.
What stays clean is the designs themselves, which froze before anyone scored them there.
2020 is never a cutoff.
No third-party rating, poll, betting line or committee rank enters anything, the iterative algorithm is never an input, and program identity never crosses a season.
The competitor boundary moves only where the question forces it: the pure arm sees no rating of any kind, while the hybrid takes the graph as its starting point because correcting it is the whole design, and conference information never goes past a same-conference flag on a game.
Predictions come from ratings frozen at the cut plus the shared home field, exactly as in the earlier experiments.

One number needs its caveat before the tables.
The graph scores 0.5352 on these six cuts, well below its 0.5536 on the full validation, mostly because 2019 is an easy season.
Only differences inside the cuts mean anything here, and comparing these pooled numbers against other experiments' pooled numbers would lie.
The round spent 744,494 cells on pure designs and 637,467 on hybrid ones before the limit hit.

| Method | Log loss | Week 8 | Week 12 | Difference vs graph |
| --- | ---: | ---: | ---: | --- |
| Hybrid, ridge control | **0.5333** | 0.5321 | 0.5363 | -0.0019 [-0.0050, +0.0011] |
| Hybrid, TabPFN correction | 0.5345 | 0.5339 | 0.5363 | -0.0006 [-0.0024, +0.0010] |
| Full graph | 0.5352 | 0.5347 | 0.5366 | |
| **TabPFN pure, games in context** | 0.5365 | 0.5355 | 0.5392 | +0.0013 [-0.0050, +0.0082] |
| ID ridge, same games | 0.5397 | 0.5397 | 0.5398 | +0.0045 [+0.0001, +0.0094] |

## The pure arm: the model is the graph solver

Each game through the cut becomes one context row, plus its swapped twin.
A row carries anonymous categorical IDs for both teams (FBS and FCS in one graph, around 256 teams), a season slot, venue, a same-conference flag, the week and both divisions, eight columns in all, and the target is the margin capped at 45.
The graph's margin transform deliberately stays out, because a conditional mean of transformed margins would not be a spread in points.
Two whole earlier seasons ride along with disjoint IDs, purely to teach the prior, and 2020 stays out of the context since its broken schedule would teach the wrong one.
Queries are neutral round-robin pairs, twelve rounds in both directions with the same-conference flag off, and least squares closes the ratings at scale 1.

It won four of the six cuts, all of 2018 and 2019, and lost 2021 outright.

| Cut | TabPFN pure | Graph |
| --- | ---: | ---: |
| 2018 w8 | **0.5349** | 0.5357 |
| 2018 w12 | **0.5516** | 0.5533 |
| 2019 w8 | **0.5060** | 0.5086 |
| 2019 w12 | **0.4942** | 0.4979 |
| 2021 w8 | 0.5677 | **0.5615** |
| 2021 w12 | 0.5941 | **0.5777** |

The control is what makes this interesting rather than merely close.
Plain ridge on the same current games and IDs, with no transform, no FCS prior and no scale, scores 0.5397, so TabPFN gains 0.0032 over raw least squares by learning the prior and the shrinkage from the context itself.
What still separates the graph is the hand-tuned package around the same linear algebra: the win bonus, the total deflation, the FCS prior mean, the conference expansion and a scale fitted on earlier seasons.
The ratings correlate about 0.98 with the graph and come out more spread out (sd 10.4-12.6 against 9.5-11.4), which points at the one lever the budget never tested.
A scale from earlier seasons would need pure ratings at earlier same-week cuts, and each of those is another API call, so it stays a new design for a future protocol rather than something to sneak into the confirmation.

Five pure TabPFN designs were measured, and the deaths were instructive (2019 week 8, where the graph scores 0.5086).
The current season alone in context gave 0.5112, which makes the past seasons the largest single gain in the arm.
Four past seasons without swapped twins gave 0.5088, so antisymmetry is worth more than more history.
Raw aggregates as hint columns beside the IDs were a disaster at 0.5752, because the model takes the shortcut and stops resolving the graph.
Real pairs with rich team state, the design closest to the earlier [tabpfn](../tabpfn/README.md) experiment, pooled 0.5125 over 2019 against the graph's 0.5052; TabPFN beat ridge on those same features by 0.0025, but the representation cannot see the graph, and no estimator fixes that.
Win classification and a total-points column never ran, for budget reasons.

## The hybrid arm: a correction numpy makes better

Training rows are future games of week-8 and week-12 cutoffs in strictly earlier seasons, and the target is the margin minus the graph spread.
Each row carries the spread, differences of the two teams' cutoff diagnostics (games, posterior sd from the graph matrix, seen-residual summaries, wins minus expected, schedule strength, pace, close-game and home shares, supervised minus graph), a few shared levels and the setting.
Neutral round-robin queries aggregate into one correction per team by least squares.
Two choices keep it honest.
The correction's constant and graph-linear parts are projected out, because otherwise the corrector mostly re-expands the graph's scale, and that is calibration in disguise: multiplying the graph by 1.04 already gains 0.0007 on development, more than the TabPFN hybrid gains in total.
What remains gets shrunk to 0.25, picked from a declared grid, because TabPFN barely shrinks on its own when the label is almost all noise; its corrections ran 1.6 to 3.1 points of spread across designs (1.6-1.9 for the frozen one) against an optimum near 0.7-1.0.

The frozen hybrid scores 0.5345, -0.0006 against the graph with an interval from -0.0024 to +0.0010, winning four cuts and losing two, at Spearman 0.9983-0.9989 with the graph.
Read alone that sounds like a small positive contribution, and the control says it is not.
Ridge on the identical rows scores 0.5333 (-0.0019 after the same orthogonalization, interval [-0.0050, +0.0011], with its penalty picked on a development grid, so discount it for selection).
TabPFN's contribution relative to the cheap control is negative, and that repeated across three independent designs: the game residual here, a lean nine-column per-team delta at +0.0005 against the graph, and a stack that recalibrates a cross-fitted ridge correction at -0.0002.
`label_reliability` was an instructive disaster at +0.037 to +0.055, because telling the model the label is noisy makes it discount the noise and expand the prediction, which is the opposite of the shrinkage this label needs.
Twelve hybrid TabPFN designs were measured alongside roughly 80 local evaluations, and whatever gain exists lives in week 8, when the graph knows the least.

That leaves a narrower honest claim than the round went looking for.
The graph's residuals do seem to carry a little learnable structure, at least on development, but a heavily penalized linear model extracts it at least as well as a foundation model, for free and in milliseconds.
Even the ridge interval covers zero, so the correction itself is a suggestion, not a result, until cuts this experiment has not scored say otherwise.

## Kumo Tabular does not stand in for TabPFN here

When the monthly limit ran out, NVIDIA's Kumo Tabular looked like the obvious reserve: level with TabPFN-4 on TabArena, open weights, no quota.
[`kumo.py`](kumo.py) gives it the frozen pure design unchanged, the same six development cuts, the same three categorical columns and library defaults throughout, and it fails badly.
The large model scores **0.6200** against the graph's 0.5352 and TabPFN's 0.5365, and the small one 0.6527 ([`kumo.json`](kumo.json)).

Nothing in the pipeline explains that away.
SDM keeps the high-cardinality ID columns and only adds log counts beside them, the tables are small (about 8,000 context rows, 1,560 queries, 760-770 anonymous IDs), and the predictions are plausible spreads rather than garbage.
What gives it away is the spread of the ratings: 3.2-6.9 points for Kumo-L against 9.5-11.4 for the graph, where TabPFN came out slightly wider than the graph.
Kumo seems to treat an ID seen a dozen times as weak evidence and shrink toward the average team, while TabPFN infers a strength per ID and propagates it through the schedule.
TabArena cannot see that difference, because ordinary tables rarely ask a model to solve a graph whose only signal is who played whom.

It ran locally on CPU, which was the good news: about a minute a cut for small and four to five for large, on 1.5 vCPU, with weights from `nvidia/Kumo-Tabular`.
So Kumo stays a sensible default for ordinary tabular research, where features carry the signal, and it is not a substitute in this design.
A representation that hands it raw aggregates might work much better, but that is a different design and a new protocol, not something to sneak into this check.

## What remains, in January

The Prior Labs limit resets on 2027-01-01, and both designs above are frozen as coded, controls included.
With `TABPFN_TOKEN` set and the schedules in `data/`, confirmation is one command, and the test is the same command with its own seasons.

```bash
uv run --group research python -m research.tabpfn_graph.evaluate \
    --data-dir data --seasons 2022,2023 \
    --out research/tabpfn_graph/confirmation.json
uv run --group research python -m research.tabpfn_graph.evaluate \
    --data-dir data --seasons 2024,2025 \
    --out research/tabpfn_graph/test.json
```

The evaluator loads no season past the last one requested, so the confirmation run cannot even touch the test years.
Cell costs are estimates extrapolated from development row counts, not computed from later data, since computing them would mean touching the cuts early.
Expect roughly 75k cells per week-8 pure cut and 82k per week-12 one, plus one hybrid call per season starting near 85k for 2022 and growing about 10k a season as training rows accumulate, so each split should land near half a million cells, a tenth of the monthly limit.
Every cache miss prints its exact cost before calling.
Nothing here promises the confirmation flips anything: the pure arm lost its most recent season badly, the hybrid's control is the stronger method, and both intervals cover zero.
The interesting January outcome would be the pure arm holding its tie on cuts nobody selected on, and even that would leave the graph as the practical answer.

## Regenerating development

```bash
uv run --group research python -m research.tabpfn_graph.evaluate --data-dir data
```

Schedules come from SportsDataverse (CC-BY), 2014 onward, the same files [ranking_strategies](../ranking_strategies/README.md) documents, and raw data stays out of git.
TabPFN answers cache in `.cache/tabpfn_graph/` under the labels and digests of the original scratch runs, so with that cache present the development run makes no API call at all, and it refuses to call anything when `TABPFN_TOKEN` is unset.
The cache is local only and never committed; a cold development run costs 638,256 cells, which [results.json](results.json) itemizes per call.
The product has not changed, and this experiment gives it no reason to.
