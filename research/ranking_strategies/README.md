# Ranking strategies, with the outcome as the target

A ridge regression over one graph of every FBS and FCS game beats the 2020 iterative algorithm in its most honest form, and this time the interval clears zero.
On the frozen 2024/25 test the full graph scores 0.564 log loss against 0.581 for the iterative algorithm with its scale fitted on earlier seasons, a difference of -0.0168 with a game-clustered interval from -0.0283 to -0.0056.
That is roughly three times the TabPFN gap, from numpy and no API, and most of it is not cleverness: plain Massey already takes most of the ground, because least squares adjusts for schedule strength better than the iterative min-max equilibrium does.
The product has since changed to a simpler version of this graph, without the program prior, and the root README says what the simplification cost. This folder keeps the tuned version and its evidence exactly as they were.

## Protocol, locked before exploring

The 2024/25 cuts had already been looked at three times, so selecting on them would lie.
Selection used weeks 8 and 12 of 2018, 2019, 2021, 2022 and 2023 only, and the exploration script never loaded a later season.
2020 is never a cutoff, since its schedule is broken, but its games stay in training and calibration, exactly as the TabPFN experiment treated it; we decided that up front and did not test both ways.
Every method, baseline included, gets one scalar fitted only on same-week cutoffs of strictly earlier seasons, so no method can win through calibration noise.
Predictions come from ratings frozen at the cut plus the shared home field, never from features refreshed before each game.
We froze the winner and one pre-declared labeled arm, then touched 2024/25 once.
Roughly 240 measured variants went through the validation cuts, counting grid points, which is exactly why the final test had to stay untouched until the end.

The competitor boundary matters as much as the numbers.
The iterative algorithm is never an input here: not a feature, not a prior, not an ensemble ingredient.
Classical rating methods compete on equal footing, because schedule adjustment is what they are, while supervised models see raw aggregates only, with no rating upstream.
No poll, betting line, committee rank or third-party rating enters anything.
Team identity crosses seasons in one labeled arm only, and conference identity never does; the winner uses only a same-conference flag on a game, which is grouping rather than reputation, and that choice is flagged below.

## What the families gave on validation

Pooled log loss over the ten selection cuts, 2,430 cut-game rows, since a game counts once per cutoff before it, with the representative methods rerun by the committed code ([results.json](results.json)).

| Method | Log loss | Week 8 | Week 12 |
| --- | ---: | ---: | ---: |
| **Program prior (labeled)** | **0.5514** | 0.5506 | 0.5537 |
| **Full FBS+FCS graph ridge** | **0.5536** | 0.5537 | 0.5535 |
| Ensemble, graph + supervised | 0.5549 | 0.5539 | 0.5577 |
| Supervised margin regression (ridge) | 0.5595 | 0.5586 | 0.5622 |
| Same design, TabPFN-4 | 0.5614 | 0.5612 | 0.5622 |
| Kalman random walk | 0.5603 | 0.5610 | 0.5586 |
| Ridge, raw FBS margins | 0.5604 | 0.5615 | 0.5574 |
| Massey, unregularized | 0.5619 | 0.5617 | 0.5622 |
| Offense and defense | 0.5620 | 0.5643 | 0.5556 |
| Iterative, scale from past seasons | 0.5771 | 0.5785 | 0.5734 |
| Elo with margin | 0.5824 | 0.5859 | 0.5725 |
| Colley | 0.5906 | 0.5933 | 0.5832 |
| Bradley-Terry | 0.5924 | 0.5945 | 0.5867 |
| Same design, Perpetual | 0.6043 | 0.6088 | 0.5918 |

Wins and losses alone are not enough, which Colley, Bradley-Terry and win-only Elo all show the same way.
Sequential updates also lose to solving the whole graph at once, and the Kalman version only matches plain ridge, because team strength barely drifts within a season once margins carry this much noise.
Supervised models came closer than in the TabPFN experiment, mainly by training on historical cutoffs rather than next games and by predicting margins instead of wins.
They still cannot see the whole schedule graph through raw aggregates, and adding them to the graph helped week 8 a hair while hurting week 12 more, so the ensemble died.

The dead ends are worth a paragraph, since several looked promising.
Hard blowout caps hurt badly (cap 14 gave 0.573) and only a mild cap survived; time decay, rest days, Huber and t reweighting, mismatch weighting and ordered probit on margin buckets (0.561) all went nowhere.
A hierarchical conference effect and a conference prior from last season both gave nothing, because non-conference games already identify conference strength by week 8.
Directly regressing a team's future average margin was the worst supervised idea (0.577), nonlinear feature expansions overfit, and all-pairs probit-style aggregation changed nothing once the model was linear in differences.
Extending the graph to Division II and III gave 0.5542 against 0.5540 without them, and selecting the ridge penalty per cut from past seasons tied the fixed penalty while picking wildly different values.
TabPFN didn't get called during the exploration, since its family lost and plain logistic regression had already tied it in the earlier experiment.
Matheus asked for the number instead of the argument, so a later check swapped only the estimator inside the frozen supervised design: hosted TabPFN-4 regression at its defaults, and PerpetualBooster with squared loss at the budget the spi-benchmark used, no tuning for either.
Both saw the ridge control's exact standardized rows, capped margin targets and mean-team queries, minus the intercept column, on the validation cuts alone, with no season past 2023 loaded.
TabPFN landed just behind the ridge control, 0.5614 against 0.5595, and Perpetual fell apart at 0.6043, with individual cuts swinging from 0.537 to 0.653.
Neither ensemble helped the graph either: the original 0.3 recipe gave 0.5555 with TabPFN and 0.5585 with Perpetual, against 0.5536 for the graph alone.
One caveat belongs here.
The frozen query asks about a team against the mean team, which a linear model handles exactly and a nonlinear one has to extrapolate, since no training row looks like that.
This check answers whether a fancier estimator rescues the supervised design, and it doesn't; it isn't a claim about the best ranking either library could build under a design of its own.

## The winner, and where the gain lives

The frozen design is small.
Each game through the cut becomes one weighted ridge observation, FBS and FCS teams sharing one graph, with FCS teams shrunk toward -26 points instead of zero.
A margin gets a mild cap, a three-point win bonus, a small deflation in high-scoring games, and a 10% expansion when both teams share a conference, because those margins run compressed.
Home field comes out before fitting, and one scale from earlier seasons finishes the job.

Most of the gain is the linear algebra itself.
Massey alone moves validation from 0.577 to 0.562, the margin transform and pooled FCS games reach about 0.556, and giving FCS teams their own nodes and their own games takes the rest, because beating a good FCS team is not the same observation as beating a bad one.
That last step surprised me; I expected the FCS games to be a footnote, and instead they are the largest lever after the estimator itself.
Almost every FBS team plays one, early, and the FCS graph knows what that opponent was worth.

## The frozen final test

Weeks 8 and 12 of 2024 and 2025, 1,157 games, the same cuts and scoring as the earlier experiments.

| Method | Log loss | Brier | Accuracy | Margin MAE | Difference vs iterative |
| --- | ---: | ---: | ---: | ---: | --- |
| Program prior (labeled) | **0.558** | 0.190 | 0.699 | 12.39 | -0.0230 [-0.0362, -0.0104] |
| **Full graph** | **0.564** | 0.192 | 0.697 | 12.49 | **-0.0168 [-0.0283, -0.0056]** |
| Iterative, scale from past seasons | 0.581 | 0.200 | 0.681 | 12.97 | |

The full graph takes all four cuts, by 0.021, 0.021, 0.006 and 0.027, so this is not one lucky season carrying the result.
The labeled arm, which starts each team at 90% of last regular season's rating with the weight of roughly one game, gained 0.002 on validation and 0.006 on the final test.
That gain is real in direction and uncertain in size, and it changes what the ranking means: it stops being this season's games alone and starts trusting program identity, which is precisely the reputation prior the earlier experiments kept out.
My recommendation is to keep it out of the product unless Matheus wants the best forecast more than he wants the unbiased story, because the anonymous version already clears the bar by a lot.

## Playoffs, as color rather than evidence

Final regular-season rankings ordered 18 of 22 playoff games correctly, against 14 for the iterative algorithm and 11 for the committee.
Twenty-two games cannot crown anyone, and these games already sit inside the test cuts, so read this as a sanity check.
The shape is satisfying anyway: the graph had Ohio State first before the 2024 playoff and called all eleven games, and it had Indiana first in 2025, where Indiana won it.
It also ranked Notre Dame third and fifth in seasons when the committee's field left no room for some of its top twelve, which is the usual gap between strength and resume.

## Limits and choices worth arguing with

- The same-conference expansion is the one place conference information enters, worth about 0.0004 on validation. It uses grouping, not identity or past strength, but a strict reader of "game results alone" could still drop it and lose almost nothing.
- Several frozen constants (win bonus, total deflation, FCS prior) came from a validation grid, and individually they sit inside validation noise. The frozen test says the package generalizes; it cannot vouch for each constant.
- FCS prior strength and the -26 mean are hand-set rather than fitted per cut from the past. The grid was flat around them, so fitting them would add machinery for very little.
- Sigma and home field stay fixed and shared, strength is one number, and bowl opt-outs are invisible. The postseason is in the scored games, as in every experiment here.
- The program-prior arm uses the previous regular season only. Returning production, recruiting or a longer program history would surely help that arm, and would also move it further from what this repo claims to be.

## Regenerating

```bash
uv run --group research python -m research.ranking_strategies.evaluate --data-dir data
uv run --group research python -m research.ranking_strategies.evaluate --estimator-check --data-dir data
```

Schedules come from SportsDataverse (CC-BY), 2014 onward: `gh release download cfb_schedules -R sportsdataverse/sportsdataverse-data -p 'cfb_schedules_2014.csv.gz'`.
Unlike the earlier experiments, this one needs the FCS rows in those files plus conference labels, so `model.py` parses them itself rather than asking the shared loader, which returns FBS games unless the product asks it for more.
Raw data stays out of git; the committed artifact is derived numbers and ratings.
The first command is local and free, and it leaves the estimator arms out on purpose. The second command is the estimator check above: validation only, no season past 2023 loaded, and it merges its arms into the committed results without touching the frozen test.
TabPFN answers cache in `.cache/ranking_strategies/`, which stays out of git; a cold run costs about 1.5M cells across the sixteen cutoffs that validation and its scales need, and needs `TABPFN_TOKEN`.
