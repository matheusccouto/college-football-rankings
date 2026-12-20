"""Score the frozen pure and hybrid designs on the seasons you name.

The protocol was declared before the exploration: weeks 8 and 12 of 2018,
2019 and 2021 for development, 2022/23 for confirmation, 2024/25 for the
test, and 2020 never a cutoff.
The monthly Prior Labs limit stopped the round after development, so
development is all that has run and the default here is exactly those six
cuts.
This module loads no season past the last one requested, which is what
keeps a confirmation run from even touching the test years.
Predictions come from ratings frozen at the cut plus the shared home
field, never from features refreshed before each game.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from college_football_rankings.rankings import metrics, predict
from research.evaluation import log_loss_difference, spearman
from research.ranking_strategies.evaluate import scored_games
from research.ranking_strategies.model import Season, load_season
from research.tabpfn_graph.model import (
    CUTS,
    FIRST_SEASON,
    TABPFN_ALPHA,
    Hybrid,
    TabPFN,
    id_ridge_ratings,
    orthogonalize,
    pure_ratings,
)

HERE = Path(__file__).parent
DEVELOPMENT = (2018, 2019, 2021)
Cut = tuple[int, int]
Ratings = dict[Cut, dict[str, float]]


def _summary(
    seasons: dict[int, Season], ratings: Ratings, cuts: tuple[Cut, ...]
) -> dict[str, object]:
    per_cut, pooled = {}, []
    for season, week in cuts:
        items = predict(scored_games(seasons, season, week), ratings[season, week])
        per_cut[f"{season}-w{week}"] = metrics(items)
        pooled.extend(items)
    by_week = {}
    for week in CUTS:
        items = [
            item
            for season, at in cuts
            if at == week
            for item in predict(scored_games(seasons, season, at), ratings[season, at])
        ]
        by_week[f"w{week}"] = metrics(items)
    return {"pooled": metrics(pooled), "by_week": by_week, "cuts": per_cut}


def _diagnostics(
    ratings: Ratings, graph: Ratings, corrections: Ratings, cuts: tuple[Cut, ...]
) -> dict[str, object]:
    """How far each arm sits from the graph, cut by cut."""
    result = {}
    for cut in cuts:
        teams = sorted(graph[cut])
        ours = np.array([ratings[cut][t] for t in teams])
        theirs = np.array([graph[cut][t] for t in teams])
        result[f"{cut[0]}-w{cut[1]}"] = {
            "correlation_with_graph": float(np.corrcoef(ours, theirs)[0, 1]),
            "spearman_with_graph": spearman(ours, theirs),
            "rating_sd": float(np.std(ours)),
            "graph_sd": float(np.std(theirs)),
            "mean_absolute_gap": float(np.mean(np.abs(ours - theirs))),
            "correction_sd": (
                float(np.std([corrections[cut][t] for t in teams]))
                if cut in corrections
                else None
            ),
        }
    return result


def run(
    data_dir: Path, cache_dir: Path, requested: tuple[int, ...]
) -> dict[str, object]:
    """Run every arm and control on the requested seasons' two cuts."""
    seasons = {
        s: load_season(data_dir, s) for s in range(FIRST_SEASON, max(requested) + 1)
    }
    cuts = tuple((s, w) for s in requested for w in CUTS)
    tabpfn = TabPFN(cache_dir)
    hybrid = Hybrid(seasons, tabpfn)
    graph = {cut: hybrid.graph(*cut) for cut in cuts}

    arms: dict[str, Ratings] = {
        "full_graph": graph,
        "tabpfn_pure": {cut: pure_ratings(seasons, *cut, tabpfn) for cut in cuts},
        "id_ridge": {cut: id_ridge_ratings(seasons, *cut) for cut in cuts},
    }
    corrections: dict[str, Ratings] = {}
    for estimator, name in (("tabpfn", "hybrid_tabpfn"), ("ridge", "hybrid_ridge")):
        raw: Ratings = {}
        for season in requested:
            raw.update(hybrid.corrections(season, estimator))
        corrections[name] = {cut: orthogonalize(raw[cut], graph[cut]) for cut in cuts}
        alpha = TABPFN_ALPHA if estimator == "tabpfn" else 1.0
        arms[name] = {
            cut: {
                t: graph[cut][t] + alpha * corrections[name][cut][t] for t in graph[cut]
            }
            for cut in cuts
        }

    pooled = {
        name: [
            item
            for cut in cuts
            for item in predict(scored_games(seasons, *cut), ratings[cut])
        ]
        for name, ratings in arms.items()
    }
    summaries = {}
    for name, ratings in arms.items():
        summaries[name] = _summary(seasons, ratings, cuts)
        sys.stdout.write(f"{name}: {summaries[name]['pooled']}\n")
    return {
        "note": (
            "Weeks 8 and 12, 2020 never a cutoff. Development is 2018, 2019 "
            "and 2021; 2022/23 confirmation and the 2024/25 test were "
            "declared before the exploration and have not run, because the "
            "monthly Prior Labs limit (HTTP 429) stopped the round in "
            "December 2026. Both TabPFN designs froze as coded here, with "
            "the graph's scale from strictly earlier same-week cutoffs, the "
            "pure arm at scale 1, and no poll, betting line, committee rank, "
            "third-party rating or program identity anywhere."
        ),
        "seasons": list(requested),
        "arms": summaries,
        "log_loss_vs_graph": {
            name: log_loss_difference(pooled[name], pooled["full_graph"])
            for name in arms
            if name != "full_graph"
        },
        "diagnostics": {
            name: _diagnostics(arms[name], graph, corrections.get(name, {}), cuts)
            for name in ("tabpfn_pure", "hybrid_tabpfn", "hybrid_ridge")
        },
        "ratings": {
            name: {f"{s}-w{w}": ratings[s, w] for s, w in cuts}
            for name, ratings in arms.items()
            if name in ("tabpfn_pure", "hybrid_tabpfn")
        },
        "tabpfn_calls": [asdict(call) for call in tabpfn.calls],
        "tabpfn_cells_cold": sum(call.cells for call in tabpfn.calls),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: development by default, later splits by name."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/tabpfn_graph"))
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    parser.add_argument(
        "--seasons",
        default=",".join(str(s) for s in DEVELOPMENT),
        help="comma-separated seasons, weeks 8 and 12 each",
    )
    args = parser.parse_args(argv)
    requested = tuple(int(s) for s in args.seasons.split(","))
    results = run(args.data_dir, args.cache_dir, requested)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    sys.stdout.write(f"wrote {args.out}\n")


if __name__ == "__main__":
    main()
