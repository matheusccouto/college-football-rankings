"""Temporal backtest: rank at a cutoff, score on the rest of the season.

    uv run python -m college_football_rankings.backtest --data-dir data
    uv run python -m college_football_rankings.backtest --data-dir data \
        --seasons 2025 --weeks 12 --named
    uv run python -m college_football_rankings.backtest --combine .cache/backtest-*.json

The named run is an ablation with team names shown. The seed matches, so
the random rounds match, but Swiss rounds follow each fit and diverge.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import cast

from college_football_rankings import iterative
from college_football_rankings.data import Game, load_csv, split_at_week
from college_football_rankings.decisions import MODEL, cached_usage_for
from college_football_rankings.evaluation import (
    Prediction,
    log_loss_difference,
    metrics,
    nested_scaled_ratings,
    predict,
)
from college_football_rankings.ranking import GraphConfig, rank

BASELINES = ("iterative_margin", "iterative_no_margin", "average_margin")


def _baselines(seen: list[Game], week: int) -> dict[str, dict[str, float]]:
    return {
        "iterative_margin": nested_scaled_ratings(
            seen,
            week,
            lambda games: iterative.power(games, consider_margin=True, random_state=0),
        ),
        "iterative_no_margin": nested_scaled_ratings(
            seen,
            week,
            lambda games: iterative.power(games, consider_margin=False, random_state=0),
        ),
        "average_margin": nested_scaled_ratings(seen, week, iterative.average_margin),
    }


def run_cut(
    games: list[Game],
    season: int,
    week: int,
    model: str,
    *,
    named: bool = False,
) -> dict[str, object]:
    """One cutoff for one model, baselines included."""
    seen, later = split_at_week(games, week)
    cutoff = f"{season}-w{week}" + ("-named" if named else "")
    result = rank(seen, model, cutoff, GraphConfig(named=named))
    ratings = {"decision": result.fit.ratings, **_baselines(seen, week)}
    predictions = {name: predict(later, values) for name, values in ratings.items()}
    return {
        "season": season,
        "week": week,
        "model": model,
        "named": named,
        "teams": len(result.teams),
        "games_seen": len(seen),
        "games_scored": len(predictions["decision"]),
        "pairs": result.fit.n_pairs,
        "observations": result.fit.n_observations,
        "gamma": result.fit.gamma,
        "order_inconsistency": result.fit.order_inconsistency,
        "residual_mae": result.fit.residual_mae,
        "requests": result.requests,
        "prompt_tokens": result.prompt_tokens,
        "cost": result.cost,
        "refusals": result.refusals,
        "seconds": result.seconds,
        "metrics": {name: metrics(items) for name, items in predictions.items()},
        "ratings": result.fit.ratings,
        "predictions": {
            name: [[item.game_id, item.spread, item.margin] for item in items]
            for name, items in predictions.items()
        },
    }


def _predictions(cut: dict[str, object], method: str) -> list[Prediction]:
    raw = cast("dict[str, list[list[object]]]", cut["predictions"])[method]
    return [
        Prediction(str(game_id), cast("float", spread), cast("int", margin))
        for game_id, spread, margin in raw
    ]


def combine(partials: list[Path]) -> dict[str, object]:
    """Aggregate partials, dropping raw predictions from the artifact."""
    cuts: list[dict[str, object]] = []
    for path in partials:
        cuts.extend(json.loads(path.read_text())["cuts"])
    for cut in cuts:
        label = f"{cut['season']}-w{cut['week']}" + ("-named" if cut["named"] else "")
        usage = cached_usage_for(str(cut["model"]), label, partials[0].parent)
        cut["requests"] = int(usage["requests"])
        cut["prompt_tokens"] = int(usage["prompt_tokens"])
        cut["cost"] = usage["cost"]
    cuts.sort(
        key=lambda cut: (
            str(cut["model"]),
            bool(cut["named"]),
            str(cut["season"]),
            str(cut["week"]),
        )
    )

    aggregates: dict[str, object] = {}
    for model in sorted({str(cut["model"]) for cut in cuts}):
        own = [cut for cut in cuts if cut["model"] == model and not cut["named"]]
        if not own:
            continue
        methods = ("decision", *BASELINES)
        pooled = {
            method: [item for cut in own for item in _predictions(cut, method)]
            for method in methods
        }
        aggregates[model] = {
            "cuts": len(own),
            "metrics": {method: metrics(items) for method, items in pooled.items()},
            "log_loss_vs": {
                method: log_loss_difference(pooled["decision"], pooled[method])
                for method in BASELINES
            },
            "gamma": [cut["gamma"] for cut in own],
            "order_inconsistency": [cut["order_inconsistency"] for cut in own],
            "residual_mae": [cut["residual_mae"] for cut in own],
            "prompt_tokens": sum(cast("int", cut["prompt_tokens"]) for cut in own),
            "cost": sum(cast("float", cut["cost"]) for cut in own),
            "seconds": sum(cast("float", cut["seconds"]) for cut in own),
        }

    return {
        "note": (
            "FBS vs FBS only. Ratings use games up to the cutoff; metrics "
            "cover every later game that season. Pooled numbers count a game "
            "once per cutoff that precedes it, so read them as an average "
            "over cutoffs, not as independent games."
        ),
        "cuts": [
            {key: value for key, value in cut.items() if key != "predictions"}
            for cut in cuts
        ],
        "aggregates": aggregates,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seasons", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument("--weeks", type=int, nargs="+", default=[8, 12])
    parser.add_argument(
        "--named", action="store_true", help="ablation: show team names"
    )
    parser.add_argument("--combine", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.combine:
        out = args.out or Path("artifacts/backtest.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(combine(args.combine), indent=2) + "\n")
        sys.stdout.write(f"wrote {out}\n")
        return
    cuts = []
    for season in args.seasons:
        games = load_csv(args.data_dir / f"cfb_schedules_{season}.csv.gz")
        for week in args.weeks:
            cut = run_cut(games, season, week, MODEL, named=args.named)
            cuts.append(cut)
            sys.stdout.write(
                f"{MODEL} {season} w{week}: {json.dumps(cut['metrics'])}\n",
            )
            sys.stdout.flush()
    slug = "gemini" + ("-named" if args.named else "")
    out = args.out or Path(f".cache/backtest-{slug}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cuts": cuts}, indent=2) + "\n")
    sys.stdout.write(f"wrote {out}\n")


if __name__ == "__main__":
    main()
