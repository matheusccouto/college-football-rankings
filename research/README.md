# Research

Experiments that did not become the product, kept runnable with their evidence.

| Experiment | Verdict |
| --- | --- |
| [decision_model](decision_model/README.md) | Gemini Decision 2 ranking anonymous teams tied the 2020 iterative algorithm in the backtest (0.584 against 0.584) while costing thousands of questions, so the free algorithm stayed the product. |

Each subfolder is self-contained and runs from the repo root with `uv run --group research python -m research.<experiment>.<module>`; its README gives the exact commands.
To add an experiment, copy the shape of the one that exists: code, tests and artifacts in the subfolder, a README saying what was tested and what it gave, and anything shared with the product imported from `college_football_rankings.rankings` rather than duplicated.
Code a second experiment also wants moves up a level when that experiment exists, not before.
