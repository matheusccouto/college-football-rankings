"""Generate the ranking artifact the app reads.

Generation lives here, outside the app, so a page load never calls a paid
API. The artifact carries its own provenance: model, cutoff, position bias,
order inconsistency, pair count, real cost and date.

    uv run python -m college_football_rankings.generate --csv data/cfb_2026.csv.gz
    uv run python -m college_football_rankings.generate --season 2026  # CFBD
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from college_football_rankings import iterative
from college_football_rankings.data import Game, fetch_cfbd, games_by_team, load_csv
from college_football_rankings.decisions import MODEL, cached_usage_for
from college_football_rankings.evaluation import nested_scaled_ratings
from college_football_rankings.probit import (
    HOME_FIELD,
    SIGMA,
    Observation,
    bootstrap_intervals,
    fit,
    win_probability,
)
from college_football_rankings.ranking import GraphConfig, Ranking, rank

FINAL_GRAPH = GraphConfig(random_rounds=8, swiss_waves=(6, 6))


def _records(games: list[Game]) -> dict[str, str]:
    records = {}
    for team, schedule in games_by_team(games).items():
        wins = sum(1 for game in schedule if game.margin_for(team) > 0)
        records[team] = f"{wins}-{len(schedule) - wins}"
    return records


def subsampling(result: Ranking, *, seeds: int = 20) -> dict[str, dict[str, float]]:
    """How much rating survives a sparser graph, by refitting subsets.

    Pairs drop out at random, both orders together, down to roughly the
    stated degree. This says whether the full graph earns its tokens.
    """
    pairs: dict[frozenset[str], list[Observation]] = {}
    for obs in result.observations:
        pairs.setdefault(frozenset((obs.first, obs.second)), []).append(obs)
    bundles = list(pairs.values())
    full = np.array([result.fit.ratings[team] for team in result.teams])
    degree = 2 * len(bundles) / len(result.teams)
    report = {}
    for target in (6, 12):
        keep = max(1, round(len(bundles) * target / degree))
        correlations, errors = [], []
        for seed in range(seeds):
            rnd = np.random.default_rng(seed)
            chosen = rnd.permutation(len(bundles))[:keep]
            observations = [obs for i in chosen for obs in bundles[int(i)]]
            subset = fit(result.teams, observations)
            values = np.array([subset.ratings[team] for team in result.teams])
            correlations.append(float(np.corrcoef(full, values)[0, 1]))
            errors.append(float(np.mean(np.abs(full - values))))
        report[str(target)] = {
            "correlation": float(np.mean(correlations)),
            "rating_mae": float(np.mean(errors)),
        }
    return report


def _model_artifact(
    games: list[Game],
    model: str,
    cutoff: str,
    config: GraphConfig,
) -> dict[str, object]:
    result = rank(games, model, cutoff, config)
    usage = cached_usage_for(model, cutoff, config.cache_dir)
    intervals = bootstrap_intervals(result.teams, result.observations)
    last_regular = max(game.week for game in games if game.season_type == "regular")
    iterative_points = nested_scaled_ratings(
        games,
        last_regular,
        lambda subset: iterative.power(subset, consider_margin=True, random_state=0),
    )
    iterative_order = sorted(
        iterative_points,
        key=lambda team: iterative_points[team],
        reverse=True,
    )
    records = _records(games)
    order = sorted(
        result.teams, key=lambda team: result.fit.ratings[team], reverse=True
    )
    return {
        "model": model,
        "cutoff": cutoff,
        "gamma": result.fit.gamma,
        "order_inconsistency": result.fit.order_inconsistency,
        "residual_mae": result.fit.residual_mae,
        "pairs": result.fit.n_pairs,
        "observations": result.fit.n_observations,
        "waves": result.waves,
        "requests": int(usage["requests"]),
        "prompt_tokens": int(usage["prompt_tokens"]),
        "cost_usd": usage["cost"],
        "refusals": result.refusals,
        "seconds": result.seconds,
        "subsampling": subsampling(result),
        "teams": [
            {
                "rank": position + 1,
                "team": team,
                "record": records[team],
                "power_index": round(result.fit.ratings[team], 2),
                "interval_80": [round(value, 2) for value in intervals[team]],
                "win_prob_vs_average": round(
                    win_probability(result.fit.ratings[team]),
                    3,
                ),
                "iterative_rank": iterative_order.index(team) + 1,
                "iterative_points": round(iterative_points[team], 2),
            }
            for position, team in enumerate(order)
        ],
    }


def generate(
    games: list[Game],
    cutoff: str,
    config: GraphConfig = FINAL_GRAPH,
) -> dict[str, object]:
    """Build the full artifact for one cutoff."""
    return {
        "season": games[0].season,
        "cutoff": cutoff,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "games": len(games),
        "last_game_date": max(game.start_date for game in games)[:10],
        "sigma": SIGMA,
        "home_field": HOME_FIELD,
        "graph": {
            "random_rounds": config.random_rounds,
            "swiss_waves": list(config.swiss_waves),
            "degree": config.degree,
            "seed": config.seed,
        },
        **_model_artifact(games, MODEL, cutoff, config),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="local SportsDataverse schedules CSV")
    parser.add_argument("--season", type=int, help="fetch this season from CFBD")
    parser.add_argument("--cutoff", help="label stored in the artifact and cache key")
    parser.add_argument("--out", type=Path, default=Path("artifacts/ranking.json"))
    args = parser.parse_args(argv)

    if args.csv:
        games = load_csv(args.csv)
    elif args.season:
        games = fetch_cfbd(args.season)
    else:
        parser.error("give --csv or --season")
    cutoff = (
        args.cutoff
        or f"{games[0].season}-through-{max(g.start_date for g in games)[:10]}"
    )
    artifact = generate(games, cutoff)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n")
    sys.stdout.write(f"wrote {args.out} ({cutoff}, {len(games)} games)\n")


if __name__ == "__main__":
    main()
