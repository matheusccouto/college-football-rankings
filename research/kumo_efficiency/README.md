# One Kumo table with raw efficiency, against the graph

Matheus asked for a simple, direct solution that is just Kumo, much better than the current frontier, validated over as many years as the data supports so the result cannot be chance.
The target is at least 0.015 log loss below the ridge graph from [ranking_strategies](../ranking_strategies/README.md) on the same cuts and games, with a game-clustered interval below zero, and ahead of the labeled program-prior arm too.
This file records the protocol before any design ran, and the results will replace this paragraph when the round finishes.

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
