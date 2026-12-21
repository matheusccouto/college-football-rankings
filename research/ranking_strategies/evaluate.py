"""Select on 2018-2023 cutoffs, then touch 2024/25 once with the frozen design.

The protocol was locked before any exploration. Selection cuts are weeks
8 and 12 of 2018, 2019, 2021, 2022 and 2023; 2020 is never a cutoff,
though its games stay in training and calibration, exactly as the TabPFN
experiment's honest baseline treated it. Every method, baseline included,
gets one scalar fitted only on same-week cutoffs of strictly earlier
seasons, and predictions come from frozen cutoff ratings plus the shared
home field and nothing else.
"""

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np

from college_football_rankings.rankings import (
    Game,
    games_by_team,
    split_at_week,
)
from research.baselines import power
from research.evaluation import (
    load_committee,
    load_playoff_fields,
    log_loss_difference,
    metrics,
    ordering_accuracy,
    positions,
    predict,
)
from research.ranking_strategies.model import (
    Season,
    bradley_terry,
    colley,
    elo,
    full_graph,
    kalman,
    load_season,
    offense_defense,
    ridge_fbs,
    supervised_data,
    supervised_margin,
)

HERE = Path(__file__).parent
FIRST_SEASON = 2014
VALIDATION = tuple((s, w) for s in (2018, 2019, 2021, 2022, 2023) for w in (8, 12))
FINAL = tuple((s, w) for s in (2024, 2025) for w in (8, 12))
FINAL_WEEKS = {2024: 15, 2025: 15}
PLAYOFF_SIZE = 12
ESTIMATOR_METHODS = (
    "supervised_tabpfn",
    "supervised_perpetual",
    "ensemble_graph_tabpfn",
    "ensemble_graph_perpetual",
)
Ratings = dict[str, float] | None
Builder = Callable[[int, int], Ratings]


class Method:
    """Raw ratings per cutoff, plus a scale fitted only on earlier seasons."""

    def __init__(self, seasons: dict[int, Season], build: Builder) -> None:
        """Remember the data and how this method rates one cutoff."""
        self.seasons = seasons
        self.build = build
        self.cache: dict[tuple[int, int], Ratings] = {}
        self.scales: dict[tuple[int, int], float] = {}

    def raw(self, season: int, week: int) -> Ratings:
        """Unscaled ratings, computed once per cutoff."""
        if (season, week) not in self.cache:
            self.cache[season, week] = self.build(season, week)
        return self.cache[season, week]

    def scale(self, season: int, week: int) -> float:
        """One scalar minimizing log loss on earlier same-week cutoffs."""
        if (season, week) in self.scales:
            return self.scales[season, week]
        history = []
        for past in range(FIRST_SEASON, season):
            values = self.raw(past, week)
            if values is not None:
                history.append((scored_games(self.seasons, past, week), values))
        if not history:
            return 1.0

        def loss(scale: float) -> float:
            items = [
                item
                for games, values in history
                for item in predict(games, {t: scale * v for t, v in values.items()})
            ]
            return sum(item.log_loss for item in items) / len(items)

        low, high = 0.0, 200.0
        for _ in range(80):  # golden section
            ratio = (math.sqrt(5) - 1) / 2
            a, b = high - ratio * (high - low), low + ratio * (high - low)
            low, high = (low, b) if loss(a) < loss(b) else (a, high)
        self.scales[season, week] = (low + high) / 2
        return self.scales[season, week]

    def ratings(self, season: int, week: int) -> dict[str, float]:
        """Calibrated ratings in points, centered on an average team."""
        values = self.raw(season, week)
        if values is None:
            msg = f"method cannot rate {season} week {week}"
            raise ValueError(msg)
        scale, mean = self.scale(season, week), float(np.mean(list(values.values())))
        return {t: scale * (v - mean) for t, v in values.items()}


def scored_games(seasons: dict[int, Season], season: int, week: int) -> list[Game]:
    """Later FBS games whose teams the baseline could rate at the cut."""
    seen, later = split_at_week(seasons[season].fbs, week)
    known = set(games_by_team(seen))
    return [g for g in later if {g.home_team, g.away_team} <= known]


def methods(seasons: dict[int, Season]) -> dict[str, Method]:
    """Every representative family, sharing one data load and caches."""

    def make(fn: Callable[[dict[int, Season], int, int], Ratings]) -> Method:
        return Method(seasons, lambda s, w: fn(seasons, s, w))

    result = {
        "iterative_honest": Method(
            seasons,
            lambda s, w: power(
                split_at_week(seasons[s].fbs, w)[0], consider_margin=True
            ),
        ),
        "massey": make(lambda d, s, w: ridge_fbs(d, s, w, lam=0.001)),
        "colley": make(colley),
        "bradley_terry": make(bradley_terry),
        "elo_margin": make(elo),
        "kalman": make(kalman),
        "offense_defense": make(offense_defense),
        "ridge_fbs": make(ridge_fbs),
        "supervised_margin": make(supervised_margin),
        "supervised_tabpfn": make(
            lambda d, s, w: supervised_margin(d, s, w, estimator="tabpfn")
        ),
        "supervised_perpetual": make(
            lambda d, s, w: supervised_margin(d, s, w, estimator="perpetual")
        ),
        "full_graph": make(full_graph),
        "program_prior": make(lambda d, s, w: full_graph(d, s, w, program=True)),
    }

    def ensemble(name: str) -> Builder:
        """Blend the graph with one supervised arm, at the original weight."""

        def build(season: int, week: int) -> Ratings:
            graph, supervised = result["full_graph"], result[name]
            if supervised.raw(season, week) is None:
                return None
            first = graph.ratings(season, week)
            second = supervised.ratings(season, week)
            return {t: (first[t] + 0.3 * second.get(t, 0.0)) / 1.3 for t in first}

        return build

    result["ensemble_graph_supervised"] = Method(seasons, ensemble("supervised_margin"))
    result["ensemble_graph_tabpfn"] = Method(seasons, ensemble("supervised_tabpfn"))
    result["ensemble_graph_perpetual"] = Method(
        seasons, ensemble("supervised_perpetual")
    )
    return result


def _summary(
    seasons: dict[int, Season], method: Method, cuts: tuple[tuple[int, int], ...]
) -> dict[str, object]:
    per_cut, pooled = {}, []
    for season, week in cuts:
        items = predict(
            scored_games(seasons, season, week), method.ratings(season, week)
        )
        per_cut[f"{season}-w{week}"] = metrics(items)
        pooled.extend(items)
    by_week = {}
    for week in sorted({w for _, w in cuts}):
        items = [
            item
            for season, at in cuts
            if at == week
            for item in predict(
                scored_games(seasons, season, at), method.ratings(season, at)
            )
        ]
        by_week[f"w{week}"] = metrics(items)
    return {"pooled": metrics(pooled), "by_week": by_week, "cuts": per_cut}


def _playoffs(
    seasons: dict[int, Season], all_methods: dict[str, Method]
) -> list[dict[str, object]]:
    committee, fields = load_committee(), load_playoff_fields()
    result: list[dict[str, object]] = []
    for season, week in FINAL_WEEKS.items():
        seen, later = split_at_week(seasons[season].fbs, week)
        ranks = committee[season, week + 1]
        field = set(fields.get(season, {}))
        games = [
            g
            for g in later
            if g.season_type != "regular" and {g.home_team, g.away_team} <= field
        ]
        values = {
            "full_graph": all_methods["full_graph"].ratings(season, week),
            "program_prior": all_methods["program_prior"].ratings(season, week),
            "iterative": all_methods["iterative_honest"].ratings(season, week),
            "committee": {t: -float(ranks.get(t, 999)) for t in games_by_team(seen)},
        }
        ours = positions(values["full_graph"])
        result.append(
            {
                "season": season,
                "games_through_week": week,
                "playoff_games": len(games),
                "ordering": {n: ordering_accuracy(games, v) for n, v in values.items()},
                "log_loss": {
                    n: metrics(predict(games, v))["log_loss"]
                    for n, v in values.items()
                    if n != "committee"
                },
                "our_top12": [
                    t for t, _ in sorted(ours.items(), key=lambda i: i[1])[:12]
                ],
                "playoff_field_in_our_top12": len(
                    field & {t for t, p in ours.items() if p <= PLAYOFF_SIZE}
                ),
                "games": [
                    {
                        "home": g.home_team,
                        "away": g.away_team,
                        "margin": g.home_margin,
                        "full_graph": [ours.get(g.home_team), ours.get(g.away_team)],
                        "committee": [ranks.get(g.home_team), ranks.get(g.away_team)],
                    }
                    for g in games
                ],
            }
        )
    return result


def run(data_dir: Path) -> dict[str, object]:
    """Run validation for every family, then the frozen final test and playoffs."""
    seasons = {s: load_season(data_dir, s) for s in range(FIRST_SEASON, 2026)}
    all_methods = methods(seasons)
    validation = {}
    # The estimator check is its own command below, because it needs a
    # TabPFN token and spends cells. This run stays local and free.
    for name, method in all_methods.items():
        if name in ESTIMATOR_METHODS:
            continue
        validation[name] = _summary(seasons, method, VALIDATION)
        sys.stdout.write(f"validation {name}: {validation[name]['pooled']}\n")
    final, pooled = {}, {}
    for name in ("full_graph", "program_prior", "iterative_honest"):
        method = all_methods[name]
        final[name] = _summary(seasons, method, FINAL)
        final[name]["ratings"] = {f"{s}-w{w}": method.ratings(s, w) for s, w in FINAL}
        pooled[name] = [
            item
            for s, w in FINAL
            for item in predict(scored_games(seasons, s, w), method.ratings(s, w))
        ]
        sys.stdout.write(f"final {name}: {final[name]['pooled']}\n")
    return {
        "note": (
            "Selection on weeks 8 and 12 of 2018, 2019, 2021, 2022 and 2023 only. "
            "The full graph and the labeled program-prior arm were frozen before "
            "2024/25 were touched, and no other design ran on the final cuts. "
            "Every scale comes from strictly earlier same-week cutoffs."
        ),
        "validation": validation,
        "final": final,
        "final_log_loss_vs_iterative": {
            name: log_loss_difference(pooled[name], pooled["iterative_honest"])
            for name in ("full_graph", "program_prior")
        },
        "playoffs": _playoffs(seasons, all_methods),
    }


def add_estimator_check(data_dir: Path, out: Path) -> dict[str, object]:
    """Swap only the supervised estimator, on the validation cuts alone.

    The frozen test was touched once and stays that way, so this loads
    no season past 2023 and merges the new validation arms into the
    results already committed. TabPFN and Perpetual see the ridge
    control's exact rows, targets and queries, and their ensembles reuse
    the exploration's recipe without a new weight. The cutoffs that only
    calibrate scales count in the cell budget too, since the API charges
    for them all the same.
    """
    seasons = {s: load_season(data_dir, s) for s in range(FIRST_SEASON, 2024)}
    budget = {}
    for season in range(FIRST_SEASON, 2024):
        for week in (8, 12):
            data = supervised_data(seasons, season, week)
            if data is not None:
                budget[f"{season}-w{week}"] = {
                    "training_rows": len(data.rows),
                    "columns": int(data.rows.shape[1]),
                    "queries": len(data.teams),
                    "cells": (len(data.rows) + len(data.teams))
                    * int(data.rows.shape[1]),
                }
    cells = sum(int(v["cells"]) for v in budget.values())
    sys.stdout.write(f"tabpfn budget: {len(budget)} cutoffs, {cells} cells\n")
    all_methods = methods(seasons)
    results = cast("dict[str, object]", json.loads(out.read_text()))
    validation = cast("dict[str, object]", results["validation"])
    for name in ESTIMATOR_METHODS:
        summary = _summary(seasons, all_methods[name], VALIDATION)
        validation[name] = summary
        sys.stdout.write(f"validation {name}: {summary['pooled']}\n")
    results["estimator_check"] = {
        "note": (
            "TabPFN-4 regression (hosted defaults) and PerpetualBooster "
            "(squared loss, budget 1.0, no tuning) on the ridge control's "
            "exact standardized rows, capped margin targets and "
            "mean-team queries, minus the intercept column. Validation "
            "cuts only; seasons past 2023 were not loaded, and the "
            "ensembles reuse the original 0.3 recipe."
        ),
        "tabpfn_cells": cells,
        "tabpfn_cutoffs": budget,
    }
    return results


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: write results.json beside this file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    parser.add_argument(
        "--estimator-check",
        action="store_true",
        help="add TabPFN and Perpetual validation arms to the committed results",
    )
    args = parser.parse_args(argv)
    results = (
        add_estimator_check(args.data_dir, args.out)
        if args.estimator_check
        else run(args.data_dir)
    )
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    sys.stdout.write(f"wrote {args.out}\n")


if __name__ == "__main__":
    main()
