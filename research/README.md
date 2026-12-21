# Research

Attempts to beat the product, kept runnable with their evidence.

| Experiment | Verdict |
| --- | --- |
| [decision_model](decision_model/README.md) | Gemini Decision 2 ranking anonymous teams tied the 2020 iterative algorithm in the backtest (0.584 against 0.584) while costing thousands of questions, so the free algorithm stayed the product. |

| [tabpfn](tabpfn/README.md) | TabPFN-4 on raw game facts, with no rating upstream, finished ahead of the iterative algorithm in all four cutoffs (0.576 against 0.585), but the clustered interval covers zero, half the gap is the baseline's noisy scale, and plain logistic regression ties it. |

| [ranking_strategies](ranking_strategies/README.md) | A ridge over one FBS and FCS graph, selected on 2018-2023 and frozen before the test, beat the iterative algorithm in its most honest form on 2024/25 (0.564 against 0.581, interval clear of zero). Whether the product should change is Matheus's call. |

| [tabpfn_graph](tabpfn_graph/README.md) | TabPFN given only games with anonymous IDs resolved the schedule graph in context and tied the hand-tuned ridge on development (0.5365 against 0.5352, interval covering zero), while a TabPFN correction to the graph lost to plain ridge on the same rows. The monthly API limit stopped the round, so confirmation and the test wait for January with both designs frozen. |

| [kumo_efficiency](kumo_efficiency/README.md) | One Kumo table of raw box and play-by-play efficiency tied the graph on 2010-2017 (0.5564 against 0.5559) and lost confirmation (0.5606 against 0.5531), with ridge ahead on identical rows. The ceiling diagnostic puts the whole efficiency signal at a few thousandths once schedule adjustment is solved, so the 0.015 target was never in this data. |

Each subfolder is self-contained and runs from the repo root with `uv run --group research python -m research.<experiment>.<module>`; its README gives the exact commands.
To add an experiment, copy the shape of the ones that exist: code, tests and artifacts in the subfolder, a README saying what was tested and what it gave, and anything shared with the product imported from `college_football_rankings.rankings` rather than duplicated.
Code a second experiment also wants moves up a level when that experiment exists, not before; `probit.py` and `evaluation.py` got there that way.
