"""Regenerate the experiment's three artifacts; commands in the README.

Answers come from ``.cache/`` when they exist, so a rerun over the committed
cuts needs no API key and makes no request, on a machine that has the cache.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np

from college_football_rankings.rankings import (
    HOME_FIELD,
    Game,
    fetch_cfbd,
    load_csv,
    records,
    split_at_week,
)
from research.baselines import (
    average_margin,
    power,
)
from research.decision_model.model import (
    MODEL,
    SEED,
    Ranking,
    rank,
)
from research.evaluation import (
    SIGMA,
    Prediction,
    load_committee,
    load_playoff_fields,
    log_loss_difference,
    metrics,
    nested_scaled_ratings,
    ordering_accuracy,
    positions,
    predict,
    spearman,
    win_probability,
)
from research.probit import bootstrap_intervals, fit, pair_bundles

HERE = Path(__file__).parent
BACKTEST_CUTS = ((2024, 8), (2024, 12), (2025, 8), (2025, 12))
NAMED_CUT = (2025, 12)  # ablation: same seed, team names shown
# (season, regular-season week the ranking may see); the committee release
# is the following week. Mid-November and final for 2024 and 2025, final
# only for 2026, whose postseason was still being played.
COMMITTEE_CUTS = ((2024, 12), (2024, 15), (2025, 12), (2025, 15), (2026, 14))
FINAL_WEEKS = {2024: 15, 2025: 15, 2026: 14}
TOP_25 = 25
PLAYOFF_SIZE = 12
BYES = 4
UNFINISHED_SEASON = 2026


def _seasons(data_dir: Path, wanted: set[int]) -> dict[int, list[Game]]:
    return {s: load_csv(data_dir / f"cfb_schedules_{s}.csv.gz") for s in sorted(wanted)}


def _backtest_cut(
    games: list[Game], season: int, week: int, *, named: bool = False
) -> tuple[dict[str, object], dict[str, list[Prediction]]]:
    """Rank after ``week``, score every method on the rest of the season."""
    seen, later = split_at_week(games, week)
    result = rank(seen, f"{season}-w{week}" + ("-named" if named else ""), named=named)
    ratings = {
        "decision": result.fit.ratings,
        "iterative_margin": nested_scaled_ratings(
            seen, week, lambda g: power(g, consider_margin=True)
        ),
        "iterative_no_margin": nested_scaled_ratings(seen, week, power),
        "average_margin": nested_scaled_ratings(seen, week, average_margin),
    }
    predictions = {name: predict(later, values) for name, values in ratings.items()}
    cut = {
        "season": season,
        "week": week,
        "named": named,
        "teams": len(result.teams),
        "games_seen": len(seen),
        "games_scored": len(predictions["decision"]),
        "pairs": result.fit.n_pairs,
        "observations": result.fit.n_observations,
        "gamma": result.fit.gamma,
        "order_inconsistency": result.fit.order_inconsistency,
        "residual_mae": result.fit.residual_mae,
        "refusals": result.refusals,
        "metrics": {name: metrics(items) for name, items in predictions.items()},
        "ratings": result.fit.ratings,
    }
    sys.stdout.write(f"{season} w{week}{' named' if named else ''}: {cut['metrics']}\n")
    return cut, predictions


def run_backtest(data_dir: Path) -> dict[str, object]:
    """All cuts plus the named ablation in one pass, pooled over the cuts."""
    games = _seasons(data_dir, {season for season, _ in BACKTEST_CUTS})
    runs = [_backtest_cut(games[s], s, w) for s, w in BACKTEST_CUTS]
    named = _backtest_cut(games[NAMED_CUT[0]], *NAMED_CUT, named=True)
    methods = list(runs[0][1])
    pooled = {m: [p for _cut, preds in runs for p in preds[m]] for m in methods}
    return {
        "note": (
            "FBS vs FBS only. Ratings use games up to the cutoff; metrics "
            "cover every later game that season. Pooled numbers count a game "
            "once per cutoff that precedes it, so read them as an average "
            "over cutoffs, not as independent games."
        ),
        "model": MODEL,
        "cuts": [cut for cut, _preds in (*runs, named)],
        "pooled": {
            "cuts": len(runs),
            "metrics": {m: metrics(items) for m, items in pooled.items()},
            "log_loss_vs": {
                m: log_loss_difference(pooled["decision"], pooled[m])
                for m in methods
                if m != "decision"
            },
            "gamma": [cut["gamma"] for cut, _ in runs],
            "order_inconsistency": [cut["order_inconsistency"] for cut, _ in runs],
            "residual_mae": [cut["residual_mae"] for cut, _ in runs],
        },
    }


def _committee_cut(
    games: list[Game],
    season: int,
    week: int,
    committee: dict[str, int],
    playoff: dict[str, int],
) -> dict[str, object]:
    """One committee release against a ranking frozen the day before it.

    The committee publishes a top 25 and nothing else, so everyone below it
    is censored rather than tied for 26th, and it gives an order without
    probabilities, so the future comparison is ordering accuracy rather
    than an invented log loss conversion.
    """
    seen, later = split_at_week(games, week)
    result = rank(seen, f"{season}-w{week}")
    ours = positions(result.fit.ratings)
    ranked = [team for team in committee if team in ours]
    committee_order = np.array([committee[t] for t in ranked], dtype=float)
    our_order = np.array([ours[t] for t in ranked], dtype=float)
    disagreements = sorted(
        (
            {
                "team": t,
                "committee": committee[t],
                "ours": ours[t],
                "gap": ours[t] - committee[t],
            }
            for t in ranked
        ),
        key=lambda row: abs(int(row["gap"])),
        reverse=True,
    )
    our_top25 = {t for t, position in ours.items() if position <= TOP_25}
    # Higher is better for every method, so committee rank flips sign and an
    # unranked team sits below every ranked one. Raw iterative values are
    # enough here, since ordering accuracy never touches a scale.
    methods = {
        "decision": result.fit.ratings,
        "iterative_margin": power(seen, consider_margin=True),
        "committee": {t: -float(committee.get(t, 999)) for t in ours},
    }
    both = [g for g in later if g.home_team in committee and g.away_team in committee]
    either = [g for g in later if g.home_team in committee or g.away_team in committee]
    cut: dict[str, object] = {
        "season": season,
        "games_through_week": week,
        "committee_release_week": week + 1,
        "games_seen": len(seen),
        "games_after": len(later),
        "top25_overlap": len(our_top25 & set(committee)),
        "rank_correlation_ranked": spearman(committee_order, our_order),
        "mean_displacement": float(np.mean(np.abs(our_order - committee_order))),
        "disagreements": disagreements[:6],
        "ours_top25_unranked_by_committee": sorted(
            ({"team": t, "ours": ours[t]} for t in our_top25 - set(committee)),
            key=lambda row: int(row["ours"]),
        ),
        "future_both_ranked": {
            n: ordering_accuracy(both, v) for n, v in methods.items()
        },
        "future_either_ranked": {
            n: ordering_accuracy(either, v) for n, v in methods.items()
        },
        "our_top12": [
            t for t, _ in sorted(ours.items(), key=lambda i: i[1])[:PLAYOFF_SIZE]
        ],
    }
    if week == FINAL_WEEKS[season]:
        field = set(playoff)
        if len(field) < PLAYOFF_SIZE:  # byes not yet scheduled
            field |= {t for t, r in committee.items() if r <= BYES}
        cut["playoff_field"] = sorted(field)
        cut["playoff_in_our_top12"] = len(field & set(cut["our_top12"]))
        cut["playoff_our_positions"] = {t: ours.get(t) for t in sorted(field)}
    sys.stdout.write(f"{season} through w{week}: overlap {cut['top25_overlap']}/25\n")
    return cut


def _pool(cuts: list[dict[str, object]], key: str) -> dict[str, object]:
    pooled: dict[str, object] = {}
    for method in ("decision", "iterative_margin", "committee"):
        entries = [
            entry
            for cut in cuts
            if (entry := cast("dict[str, dict[str, float] | None]", cut[key])[method])
            is not None
        ]
        n = sum(entry["n"] for entry in entries)
        hits = sum(entry["hits"] for entry in entries)
        pooled[method] = {"n": n, "hits": hits, "accuracy": hits / n if n else None}
    return pooled


def run_committee(data_dir: Path) -> dict[str, object]:
    """Agreement with the committee, and who reads the future better."""
    games = _seasons(data_dir, {season for season, _ in COMMITTEE_CUTS})
    committee, fields = load_committee(), load_playoff_fields()
    cuts = [
        _committee_cut(games[s], s, w, committee[s, w + 1], fields.get(s, {}))
        for s, w in COMMITTEE_CUTS
    ]
    finished = [cut for cut in cuts if cut["season"] != UNFINISHED_SEASON]
    return {
        "note": (
            "The committee ranks resume; the Power Index ranks predictive "
            "strength. Disagreement is not an error by definition, so "
            "agreement and future ordering accuracy are reported separately. "
            "Pooled future numbers cover finished seasons only and count a "
            "game once per release that precedes it."
        ),
        "cuts": cuts,
        "pooled_future_both_ranked": _pool(finished, "future_both_ranked"),
        "pooled_future_either_ranked": _pool(finished, "future_either_ranked"),
    }


def _subsampling(result: Ranking) -> dict[str, dict[str, float]]:
    """How much rating survives a sparser graph, by refitting subsets."""
    bundles = pair_bundles(result.observations)
    full = np.array([result.fit.ratings[team] for team in result.teams])
    degree = 2 * len(bundles) / len(result.teams)
    report = {}
    for target in (6, 12):
        keep = max(1, round(len(bundles) * target / degree))
        correlations, errors = [], []
        for seed in range(20):
            chosen = np.random.default_rng(seed).permutation(len(bundles))[:keep]
            subset = fit(result.teams, [o for i in chosen for o in bundles[int(i)]])
            values = np.array([subset.ratings[team] for team in result.teams])
            correlations.append(float(np.corrcoef(full, values)[0, 1]))
            errors.append(float(np.mean(np.abs(full - values))))
        report[str(target)] = {
            "correlation": float(np.mean(correlations)),
            "rating_mae": float(np.mean(errors)),
        }
    return report


def ranking_artifact(games: list[Game], cutoff: str) -> dict[str, object]:
    """Build the published ranking: degree 20, intervals, and its own provenance."""
    result = rank(games, cutoff, random_rounds=8, swiss_waves=(6, 6))
    intervals = bootstrap_intervals(result.teams, result.observations)
    last_regular = max(g.week for g in games if g.season_type == "regular")
    iterative_points = nested_scaled_ratings(
        games, last_regular, lambda g: power(g, consider_margin=True)
    )
    iterative_positions = positions(iterative_points)
    team_records = records(games)
    order = sorted(result.teams, key=lambda t: result.fit.ratings[t], reverse=True)
    return {
        "season": games[0].season,
        "cutoff": cutoff,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "games": len(games),
        "last_game_date": max(g.start_date for g in games)[:10],
        "sigma": SIGMA,
        "home_field": HOME_FIELD,
        "graph": {
            "random_rounds": 8,
            "swiss_waves": [6, 6],
            "degree": 20,
            "seed": SEED,
        },
        "model": MODEL,
        "gamma": result.fit.gamma,
        "order_inconsistency": result.fit.order_inconsistency,
        "residual_mae": result.fit.residual_mae,
        "pairs": result.fit.n_pairs,
        "observations": result.fit.n_observations,
        "waves": result.waves,
        "refusals": result.refusals,
        "subsampling": _subsampling(result),
        "teams": [
            {
                "rank": position + 1,
                "team": team,
                "record": team_records[team],
                "power_index": round(result.fit.ratings[team], 2),
                "interval_80": [round(v, 2) for v in intervals[team]],
                "win_prob_vs_average": round(
                    win_probability(result.fit.ratings[team]), 3
                ),
                "iterative_rank": iterative_positions[team],
                "iterative_points": round(iterative_points[team], 2),
            }
            for position, team in enumerate(order)
        ],
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: ranking, backtest or committee."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ranking = sub.add_parser("ranking", help="the published ranking for one season")
    ranking.add_argument("--csv", type=Path, help="local SportsDataverse schedules CSV")
    ranking.add_argument("--season", type=int, help="fetch this season from CFBD")
    ranking.add_argument("--cutoff", help="label stored in the artifact and cache key")
    for name in ("backtest", "committee"):
        sub.add_parser(name).add_argument("--data-dir", type=Path, default=Path("data"))
    for command in sub.choices.values():
        command.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.command == "ranking":
        if args.csv:
            games = load_csv(args.csv)
        elif args.season:
            games = fetch_cfbd(args.season)
        else:
            parser.error("give --csv or --season")
        cutoff = args.cutoff or (
            f"{games[0].season}-through-{max(g.start_date for g in games)[:10]}"
        )
        artifact = ranking_artifact(games, cutoff)
    elif args.command == "backtest":
        artifact = run_backtest(args.data_dir)
    else:
        artifact = run_committee(args.data_dir)
    out = args.out or HERE / f"{args.command}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2) + "\n")
    sys.stdout.write(f"wrote {out}\n")


if __name__ == "__main__":
    main()
