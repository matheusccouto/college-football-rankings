# College Football Rankings

A ranking from this season's game results alone. No poll enters it, no team name, and no credit for last season.

The page at [collegefootball.streamlit.app](https://collegefootball.streamlit.app/) is a year, a week, and the ranking, with the AP top 25 beside it and the playoff committee's ranking too in the weeks it has published one. Both are yardsticks for comparison, never inputs.
The published ranking covers 2026 through December 19, with Georgia, Notre Dame and Texas on top.

## How it works

Each game is one equation saying the home team is about this many points better than the away team, and a ridge regression finds the team strengths that disagree with the season least.
Schedule strength is not an input anywhere; it falls out of solving every game at once, because a margin against a strong opponent can only be explained by being strong yourself.
FCS teams get their own strengths and their own games, starting 26 points below an average FBS team, so beating a good FCS team is not the same observation as beating a bad one. Only FBS teams are ranked.

Three constants remain: home field is 2.5 points, a blowout stops counting past 45, and FCS teams start at -26.
Every team is also pulled toward its starting point with the weight of one game, so a single result cannot buy a full-strength rating.
Records on the page are the real records including FCS games, and the points themselves stay off it: this is a ranking, not a betting line or a win probability, which is why the product carries no probability machinery at all.

## What we cut, and what it cost

The graph came from [`research/ranking_strategies/`](research/ranking_strategies/README.md), where a tuned version beat the 2020 iterative algorithm clearly: 0.5536 log loss on validation and 0.5640 on the frozen 2024/25 test, against 0.5771 and 0.5808 for the iterative algorithm in its most honest form.
Matheus's instruction for the port was that losing a little quality for a lot of simplicity is a good trade, and that the page's job is a trustworthy ranking rather than calibrated probabilities.
So I ablated the tuned version piece by piece on the validation cuts that already existed (weeks 8 and 12 of 2018, 2019, 2021, 2022 and 2023; 2,430 cut-game rows, since a game counts once per cutoff before it), cut what cost complexity for thousandths, and only then read the frozen test to report the bill.
No constant got retuned.

| Piece, removed alone from the tuned graph | Validation log loss | Order against the tuned graph |
| --- | ---: | --- |
| Same-conference margins expanded 10% | +0.0004 | 24.4 of the top 25 stay |
| Margins deflated in high-scoring games | +0.0001 | 24.2 stay |
| Three-point win bonus | +0.0007 | 24.2 stay |
| Separate FCS shrinkage | +0.0002 | 24.7 stay |
| Blowout caps (kept, as one cap instead of two) | +0.0010 | 24.3 stay |
| FCS teams starting at -26 (kept) | +0.0012 | 24.0 stay |
| FCS teams and their games (kept) | +0.0044 | 23.5 stay |
| Home field (kept) | -0.0002 | 24.2 stay |

The conference flag was the easiest cut, since it was the only place conference labels entered the loader at all, and dropping it makes "game results alone" strictly true.
Home field is the honest exception in the other direction: removing it from the fit helped validation log loss by two ten-thousandths, which is noise, while the bias it removes is real, because schedules are not balanced between home and road. One line keeps it.
The program prior, which starts each team at most of last season's rating, was never a candidate. It is the best forecast in the repo and it changes what the ranking means.

The scale fitted on earlier seasons, the sigma and the win probability left the product whole.
A scale cannot change an order, the page never promised a probability, and the tuned graph only needed one because its win bonus and conference expansion inflated margins until a scale near 0.77 brought them back.
The simple version's points already sit on a natural margin scale: scored as-is they give 0.5547 on validation, better than the 0.5554 the research harness gets after fitting a past-season scale, and better than the tuned graph's own unscaled 0.5570.
Scoring still uses a scale inside `research/`, because there it is the yardstick that tells you whether a new order is actually better.

Here is the whole bill, with both versions scored the same way by that harness:

| | Validation | Frozen 2024/25 test |
| --- | ---: | ---: |
| Tuned graph | 0.5536 | 0.5640 |
| **The product** | **0.5554** | **0.5686** |
| 2020 iterative, honest scale | 0.5771 | 0.5808 |

Simplicity cost 0.0017 on the cuts that chose it and 0.0046 on the frozen test, which is more than validation suggested and worth saying plainly.
The product still beats the iterative algorithm by 0.0122 on that test, with a game-clustered interval from -0.0251 to -0.0002, so it keeps most of the gain that justified changing the product at all.
In order terms it correlates 0.995 with the tuned graph on both splits, keeps 23.5 of its top 25 on validation and 24.0 on the test, and moves a top-25 team about a place and a half on average, ten places at the worst.
Anyone who wants the tuned version back has it in `research/`, unchanged, with its numbers intact.

## The history stays in research

The 2020 iterative algorithm ranked this page for six years, and it took a real search to beat it: Gemini Decision 2 judging anonymous teams tied it, TabPFN-4 and Kumo tied or lost to the graph, and plain linear algebra over the whole schedule won.
[`research/`](research/) holds every attempt with its evidence, plus the iterative algorithm itself in `baselines.py` and the scoring in `evaluation.py`, since the experiments still measure themselves against both.

## Regenerating

```bash
uv sync
# SportsDataverse schedules and poll files, one pair per season, in data/
uv run python -m college_football_rankings.rankings --data-dir data
uv run streamlit run src/college_football_rankings/app.py
```

`--season 2026` fetches from CFBD instead, using `CFBD_KEY` (a free key from collegefootballdata.com/key). That path now asks for both divisions and keeps one copy per game, but nobody here has a key yet, so it has not run against the live API.
The app reads the committed `artifacts/ranking.json`, so serving it needs no secrets.
It carries every season from 2010 to 2026, a snapshot per week, the AP and committee top 25s beside each snapshot for comparison, and ESPN team IDs for logos.
Neither poll ever enters the graph; they are the yardsticks the old page compared against, and they stay that way.
Raw game data stays out of git, since CFBD terms forbid redistributing it. The current ranking uses SportsDataverse data (CC-BY, upstream College Football Data and ESPN), and logos load from the ESPN CDN.

## Checks

```bash
uv run ruff format --check && uv run ruff check && uv run ty check && uv run pytest
```
