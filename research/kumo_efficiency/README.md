# One Kumo table with raw efficiency, against the graph

Matheus asked for a simple, direct solution that is just Kumo, much better than the current frontier, validated over as many years as the data supports so the result cannot be chance.
The target is at least 0.015 log loss below the ridge graph from [ranking_strategies](../ranking_strategies/README.md) on the same cuts and games, with a game-clustered interval below zero, and ahead of the labeled program-prior arm too.
The protocol below was recorded before any design ran; the results follow it, unchanged.

## Protocol, declared before exploring

Development is weeks 8 and 12 of 2010 through 2017, sixteen cuts, and every design choice happens there.
Confirmation is weeks 8 and 12 of 2018, 2019, 2021, 2022 and 2023, run once with the design frozen.
Using 2022/23 here is deliberate: the TabPFN designs in [tabpfn_graph](../tabpfn_graph/README.md) already froze, and Matheus asked for a large validation rather than another small one.
2024/25 stay untouched in this round, the code refuses to load them, and they remain the test nobody has spent on this design.

2020 is never an evaluation or calibration cutoff, since its schedule is broken.
Its games do stay in training for later seasons, exactly as the earlier experiments treated them, which means historical training cuts inside 2020 exist even though no 2020 cut ever gets scored.
Training for any cut uses strictly earlier seasons only, from 2006 for box-score features and from 2008 where play-by-play features need coverage.
Every method, controls included, gets one scalar fitted only on same-week cutoffs of strictly earlier seasons that the method itself can rate, with 2020 skipped; a method with no earlier same-week cut keeps scale 1, because its ratings already arrive in points.
Predictions come from ratings frozen at the cut plus the shared home field, scored on later FBS games whose teams were both rateable at the cut, with bootstrap intervals clustered by game and results reported per season as well as pooled.

One caveat makes the target harder, and it is worth stating plainly.
The graph's constants were selected on 2018-2023 cuts, so the graph walks into confirmation with a selection advantage on those exact seasons.
Beating it there anyway would mean more, and losing narrowly there after winning development would need that asymmetry in the reading.

## What may enter the table

The headline design is one table and one Kumo call per cut.
A training row is a real FBS game played after a historical cutoff in a strictly earlier season, described by both teams' raw state at that cutoff, and the query asks about neutral-field pairs at the current cut.
State comes only from games through the cutoff: scores, raw ESPN box scores and, in later families, play-by-play quantities we compute ourselves from raw plays, plus the raw context of opponents in their other games.
No betting line, no ready-made EPA, WPA, PPA, success, garbage-time, havoc or line-yards column, no third-party rating, poll or committee rank, and no team name, team ID, conference or program identity enters the headline table.
The play-by-play loader reads an explicit allowlist of raw columns, and a test checks that list against a negative list, because the source files do contain spreads and EPA and selecting by prefix would eventually let one through.
A graph-plus-efficiency hybrid may run once as a labeled ceiling diagnostic, since knowing how much signal exists guides the search, but it can never become the headline: the ask was a solution that is simply Kumo.

Raw data comes from SportsDataverse (CC-BY) GitHub releases and stays out of git.
Box scores cover essentially every FBS game from 2005 on, play-by-play is usable from 2008 with non-random missing games, so the box score is the backbone and play-by-play only adds families on top.
Total yards and its components disagree before 2012, when sack yardage lands differently, so yards per play prefers total yards and any use of pass and rush components across that break gets measured rather than assumed.
Rates sum numerators and denominators before dividing, and a stat missing from some games aggregates over the games that have it.

## What happened

Kumo did not reach the target, and it did not beat the graph either.
On development (2010-2017, 16 cuts, 3,787 cut-game rows, since a game counts once per cutoff before it) the frozen Kumo design scored 0.5564 against the graph's 0.5559, a difference of +0.0005 with interval [-0.0050, +0.0061].
On confirmation (2018, 2019, 2021, 2022, 2023, 10 cuts, 2,430 cut-game rows, run once after freezing) Kumo scored 0.5606 against the graph's 0.5531, +0.0075 [+0.0006, +0.0148].
The program-prior arm stayed ahead in both splits, 0.5502 and 0.5513.
The gap to the target was never close: 0.015 below the graph would have meant roughly 0.541 on development, and nothing measured in this round, ceiling diagnostic included, came within 0.009 of that.

| method | development | w8 | w12 | confirmation | w8 | w12 |
| --- | --- | --- | --- | --- | --- | --- |
| Kumo small, frozen table | 0.5564 | 0.5534 | 0.5645 | 0.5606 | 0.5613 | 0.5588 |
| ridge, identical rows | 0.5520 | 0.5489 | 0.5605 | 0.5575 | 0.5567 | 0.5596 |
| ridge, deep table, every row | 0.5520 | 0.5479 | 0.5630 | 0.5551 | 0.5537 | 0.5592 |
| graph | 0.5559 | 0.5517 | 0.5672 | 0.5531 | 0.5536 | 0.5519 |
| program prior | 0.5502 | 0.5457 | 0.5625 | 0.5513 | 0.5507 | 0.5529 |
| ceiling: graph + efficiency ridge | 0.5540 | 0.5490 | 0.5676 | 0.5493 | 0.5477 | 0.5539 |

The ceiling row is a diagnostic, never a candidate, because the ask was a solution that is simply Kumo.
It still carries the round's main information.
Once schedule adjustment is solved by hand, raw efficiency adds only 0.0019 on development and 0.0038 on confirmation, so the signal the target needed does not appear to live in box scores and play-by-play at this granularity.
Efficiency alone did beat the graph on development under ridge (-0.0039, interval covering zero) and then lost on confirmation (+0.0020 for the deep ridge), where the graph also enjoys the selection advantage declared above.
Read together, the data helps a little and the estimator does not: ridge beat Kumo on identical rows in both splits, by 0.0044 and 0.0031.

## The frozen design

One table, one Kumo fit per cut, 31 raw features per team with both teams side by side, because Kumo did measurably better seeing levels as well as gaps.
Features cover score, yards per play and third downs from the box, success and explosiveness we computed from raw plays with our own garbage-time rule, turnovers, opponent context three hops out with the direct game excluded at each hop, and FCS games kept apart.
Training rows are real regular-season games after historical cuts every two weeks from week 4 through two weeks past the target, in strictly earlier seasons from 2008, with the margin capped at 28 and home field removed.
Context stops at 5,000 evenly spaced rows, which local CPU memory requires and which screens showed costs nothing against more rows, and queries are 64 round-robin rounds in both directions closed by least squares.
Prediction runs in batches of 256 queries after the single fit, purely so the VM does not run out of memory.

Screens on four development cuts picked among families, and those screens flattered Kumo: the chosen design looked 0.008 better than the graph there and tied it over all sixteen cuts.
That is selection noise doing what it does, and it is why the headline numbers come from full splits with scales fitted only on earlier seasons.

## Families that died

Differences instead of both teams, win classification through the shared probit, side-swapped rows, near cuts only, very early cuts, recent form, FCS extras, short training windows, unfiltered garbage time, and the full extra-feature table all lost or gained less than they cost.
Kumo large and medium, and SDM's internal column-shuffle ensembling, bought no consistent gain at three to five times the CPU.
Removing opponent context was disastrous, which confirms the bottleneck is still schedule adjustment rather than efficiency measurement.
Kumo also shrank hard: its honest scale landed near 1.4, and wider tables made the shrinkage worse, while ridge preferred its wider deep table and every row. Wider was not everything, since the extra box and play-by-play families and recent form lost in screens and never joined that table.

## The Associated Press as yardstick

Matheus was explicit that the poll cannot be an input, since a solution that waits for the AP to publish is not a solution and a poll is a third-party rating besides.
So the poll judges us instead.
Every cut in both splits had a published AP top 25 in the SportsDataverse poll file, and a cut after week W compares against the week W+1 poll, which is the one that reflects games through W.
Unranked teams are censored, not tied for 26th: games between two unranked teams leave the comparison, ranked-versus-unranked games stay because the poll did place the ranked team above everyone it left out, and the common ground is ordering accuracy rather than an invented log loss.

| future games | split | n | Kumo | graph | ridge deep | AP |
| --- | --- | --- | --- | --- | --- | --- |
| both ranked | development | 390 | 0.595 | 0.592 | 0.590 | 0.559 |
| either ranked | development | 1,311 | 0.707 | 0.712 | 0.706 | 0.692 |
| both ranked | confirmation | 237 | 0.629 | 0.637 | 0.646 | 0.636 |
| either ranked | confirmation | 880 | 0.736 | 0.739 | 0.742 | 0.722 |

One confirmation game drops out of the AP column alone because the poll tied its teams.
The reading is consistent with log loss and a little kinder: every method here orders the future better than the human consensus on the wider set, while on the hard both-ranked set Kumo led on development and trailed the graph, the ridge and the AP itself on confirmation.

## Cost and reproduction

Kumo small took roughly 150 to 175 seconds per confirmation cut on this VM's shared CPU, after table construction, and a full split is well under an hour once states are cached in process.
Nothing calls an account and nothing costs money; weights come from `nvidia/Kumo-Tabular` on Hugging Face, and SDM plus torch live in their own environment because they are not project dependencies.
Answers cache by a hash of the table's actual content, so a changed design is always a miss.

```bash
python -m research.kumo_efficiency.pbp --data-dir <data>   # once, aggregates raw plays
PYTHONPATH=.:src <kumo-env>/bin/python -m research.kumo_efficiency.run --data-dir <data> --split development
PYTHONPATH=.:src <kumo-env>/bin/python -m research.kumo_efficiency.run --data-dir <data> --split confirmation
```

Raw data comes from the official SportsDataverse GitHub releases and stays out of git: schedules from `cfb_schedules` into the data directory itself, box scores from `espn_cfb_team_box` into `box/team_box_<season>.csv.gz`, raw plays from `espn_cfb_pbp` into `pbp/play_by_play_<season>.parquet` for `pbp.py` to aggregate, and polls from `cfb_poll_analytics` into `cfb_poll_analytics_<season>.csv`.

```bash
gh release download cfb_schedules -R sportsdataverse/sportsdataverse-data -p 'cfb_schedules_2016.csv.gz' -D <data>
gh release download espn_cfb_team_box -R sportsdataverse/sportsdataverse-data -p 'team_box_2016.csv.gz' -D <data>/box
gh release download espn_cfb_pbp -R sportsdataverse/sportsdataverse-data -p 'play_by_play_2016.parquet' -D <data>/pbp
gh release download cfb_poll_analytics -R sportsdataverse/sportsdataverse-data -p 'cfb_poll_analytics_2016.csv' -D <data>
```

A missing box or play-by-play file is an error naming the release it comes from, rather than a season that silently has no efficiency.
2024/25 remain untouched, and the loader refuses them rather than trusting anyone to remember.
What stays Matheus's call: whether efficiency belongs in the graph experiment as a proper arm, since the ceiling suggests a small real gain there. The product did change afterwards, on the graph's own evidence rather than this round's; the root README has that account.
