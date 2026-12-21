"""Regenerate the TabPFN backtest, committee and playoff artifacts."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import cast

import numpy as np

from college_football_rankings.rankings import (
    Game,
    load_csv,
    split_at_week,
)
from research.baselines import (
    average_margin,
    power,
)
from research.evaluation import (
    load_committee,
    load_playoff_fields,
    log_loss_difference,
    metrics,
    nested_scaled_ratings,
    ordering_accuracy,
    positions,
    predict,
    spearman,
)
from research.tabpfn.model import FEATURES, ROUNDS, rank

HERE = Path(__file__).parent
BACKTEST_CUTS = ((2024, 8), (2024, 12), (2025, 8), (2025, 12))
COMMITTEE_CUTS = ((2024, 12), (2024, 15), (2025, 12), (2025, 15), (2026, 14))
FINAL_WEEKS = {2024: 15, 2025: 15, 2026: 14}
FIRST_TRAINING_SEASON = 2014
TOP_25 = 25
PLAYOFF_SIZE = 12
BYES = 4
UNFINISHED_SEASON = 2026


class Seasons:
    """Local schedules loaded once, keyed by season."""

    def __init__(self, data_dir: Path) -> None:
        """Remember where the SportsDataverse CSVs live."""
        self.data_dir = data_dir
        self.loaded: dict[int, list[Game]] = {}

    def __getitem__(self, season: int) -> list[Game]:
        """Load one season on first use."""
        if season not in self.loaded:
            self.loaded[season] = load_csv(
                self.data_dir / f"cfb_schedules_{season}.csv.gz"
            )
        return self.loaded[season]

    def training(self, season: int) -> dict[int, list[Game]]:
        """Every season before ``season``, and nothing from it or later."""
        return {year: self[year] for year in range(FIRST_TRAINING_SEASON, season)}


def _ratings(
    seasons: Seasons, season: int, week: int
) -> tuple[list[Game], list[Game], dict[str, float], dict[str, object]]:
    seen, later = split_at_week(seasons[season], week)
    result, budget = rank(seen, seasons.training(season), f"{season}-w{week}", week)
    detail: dict[str, object] = {
        "teams": len(result.ratings),
        "games_seen": len(seen),
        "pairs": result.n_pairs,
        "gamma": result.gamma,
        "order_inconsistency": result.order_inconsistency,
        "residual_mae": result.residual_mae,
        "budget": budget,
    }
    return seen, later, result.ratings, detail


def _prior_scaled(
    seasons: Seasons, season: int, week: int, seen: list[Game]
) -> dict[str, float]:
    """Scale iterative ratings scaled on earlier seasons, not four noisy weeks.

    The nested in-season scale is the product's own yardstick, but it
    swings a lot between cutoffs. This gives the algorithm the same past
    seasons TabPFN trains on, for one scalar, so the reader can see how
    much of any gap is calibration rather than ranking.
    """
    history = []
    for games in seasons.training(season).values():
        past_seen, past_later = split_at_week(games, week)
        history.append((past_later, power(past_seen, consider_margin=True)))

    def loss(scale: float) -> float:
        items = [
            item
            for later, values in history
            for item in predict(later, {t: scale * v for t, v in values.items()})
        ]
        return sum(item.log_loss for item in items) / len(items)

    low, high = 0.0, 200.0
    for _ in range(80):
        ratio = (math.sqrt(5) - 1) / 2
        a, b = high - ratio * (high - low), low + ratio * (high - low)
        low, high = (low, b) if loss(a) < loss(b) else (a, high)
    ratings = {
        t: (low + high) / 2 * v for t, v in power(seen, consider_margin=True).items()
    }
    mean = sum(ratings.values()) / len(ratings)
    return {t: v - mean for t, v in ratings.items()}


def _decision_ratings() -> dict[tuple[int, int], dict[str, float]]:
    artifact = json.loads((HERE.parent / "decision_model/backtest.json").read_text())
    return {
        (int(cut["season"]), int(cut["week"])): cut["ratings"]
        for cut in artifact["cuts"]
        if not cut["named"]
    }


def run_backtest(data_dir: Path) -> dict[str, object]:
    """Run the decision model's cuts, games and scoring, with TabPFN added."""
    seasons, decision = Seasons(data_dir), _decision_ratings()
    cuts, pooled = [], {}
    for season, week in BACKTEST_CUTS:
        seen, later, ratings, detail = _ratings(seasons, season, week)
        logistic, _ = rank(
            seen, seasons.training(season), f"{season}-w{week}", week, logistic=True
        )
        methods = {
            "tabpfn": ratings,
            "logistic": logistic.ratings,
            "iterative_prior_scale": _prior_scaled(seasons, season, week, seen),
            "decision": decision[season, week],
            "iterative_margin": nested_scaled_ratings(
                seen, week, lambda g: power(g, consider_margin=True)
            ),
            "iterative_no_margin": nested_scaled_ratings(seen, week, power),
            "average_margin": nested_scaled_ratings(seen, week, average_margin),
        }
        predictions = {name: predict(later, values) for name, values in methods.items()}
        for name, items in predictions.items():
            pooled.setdefault(name, []).extend(items)
        cuts.append(
            {
                "season": season,
                "week": week,
                **detail,
                "games_scored": len(predictions["tabpfn"]),
                "metrics": {n: metrics(i) for n, i in predictions.items()},
                "ratings": ratings,
            }
        )
        sys.stdout.write(f"{season} w{week}: {cuts[-1]['metrics']}\n")
    return {
        "note": (
            "Same cuts, games and scoring as research/decision_model. "
            "TabPFN trains only on seasons before the one being ranked, "
            "and no rating or schedule adjustment enters its matrix. "
            "Pooled numbers count a game once per cutoff that precedes it."
        ),
        "model": "TabPFN-4 via Prior Labs API, default settings",
        "features": list(FEATURES),
        "rounds": ROUNDS,
        "cuts": cuts,
        "pooled": {
            "metrics": {n: metrics(i) for n, i in pooled.items()},
            "log_loss_vs": {
                n: log_loss_difference(pooled["tabpfn"], i)
                for n, i in pooled.items()
                if n != "tabpfn"
            },
        },
    }


def _field(season: int, committee: dict[str, int]) -> set[str]:
    field = set(load_playoff_fields().get(season, {}))
    if len(field) < PLAYOFF_SIZE:
        field |= {team for team, place in committee.items() if place <= BYES}
    return field


def run_committee(data_dir: Path) -> dict[str, object]:
    """Agreement with the committee, the future, and the playoff itself."""
    seasons, committee = Seasons(data_dir), load_committee()
    cuts, playoffs = [], []
    for season, week in COMMITTEE_CUTS:
        seen, later, ratings, detail = _ratings(seasons, season, week)
        ranks = committee[season, week + 1]
        ours = positions(ratings)
        ranked = [team for team in ranks if team in ours]
        logistic, _ = rank(
            seen, seasons.training(season), f"{season}-w{week}", week, logistic=True
        )
        methods = {
            "tabpfn": ratings,
            "logistic": logistic.ratings,
            "iterative_prior_scale": _prior_scaled(seasons, season, week, seen),
            "iterative_margin": power(seen, consider_margin=True),
            "committee": {t: -float(ranks.get(t, 999)) for t in ours},
        }
        both = [g for g in later if g.home_team in ranks and g.away_team in ranks]
        either = [g for g in later if g.home_team in ranks or g.away_team in ranks]
        top12 = [t for t, _ in sorted(ours.items(), key=lambda i: i[1])[:PLAYOFF_SIZE]]
        cut: dict[str, object] = {
            "season": season,
            "games_through_week": week,
            **detail,
            "top25_overlap": len(
                {t for t, p in ours.items() if p <= TOP_25} & set(ranks)
            ),
            "rank_correlation_ranked": spearman(
                np.array([ranks[t] for t in ranked], dtype=float),
                np.array([ours[t] for t in ranked], dtype=float),
            ),
            "mean_displacement": float(
                np.mean([abs(ours[t] - ranks[t]) for t in ranked])
            ),
            "disagreements": sorted(
                ({"team": t, "committee": ranks[t], "ours": ours[t]} for t in ranked),
                key=lambda row: abs(int(row["ours"]) - int(row["committee"])),
                reverse=True,
            )[:6],
            "future_both_ranked": {
                n: ordering_accuracy(both, v) for n, v in methods.items()
            },
            "future_either_ranked": {
                n: ordering_accuracy(either, v) for n, v in methods.items()
            },
            "our_top12": top12,
        }
        if week == FINAL_WEEKS[season]:
            field = _field(season, ranks)
            cut["playoff_field"] = sorted(field)
            cut["playoff_in_our_top12"] = len(field & set(top12))
            if season != UNFINISHED_SEASON:
                games = [
                    g
                    for g in later
                    if g.season_type != "regular"
                    and g.home_team in field
                    and g.away_team in field
                ]
                playoffs.append(
                    {
                        "season": season,
                        "games": [
                            {
                                "home": g.home_team,
                                "away": g.away_team,
                                "margin": g.home_margin,
                                "tabpfn": [
                                    ours.get(g.home_team),
                                    ours.get(g.away_team),
                                ],
                                "committee": [
                                    ranks.get(g.home_team),
                                    ranks.get(g.away_team),
                                ],
                            }
                            for g in games
                        ],
                        "ordering": {
                            n: ordering_accuracy(games, v) for n, v in methods.items()
                        },
                    }
                )
        cuts.append(cut)
        sys.stdout.write(
            f"{season} through w{week}: overlap {cut['top25_overlap']}/25\n"
        )
    finished = [c for c in cuts if c["season"] != UNFINISHED_SEASON]
    return {
        "note": (
            "The committee ranks resume; this ranks predictive strength. "
            "Playoff ordering uses the final ranking and finished seasons "
            "only, and its sample is tiny enough to read qualitatively."
        ),
        "cuts": cuts,
        "pooled_future_both_ranked": _pool(finished, "future_both_ranked"),
        "pooled_future_either_ranked": _pool(finished, "future_either_ranked"),
        "playoffs": playoffs,
        "playoff_pooled": {
            name: {
                "n": sum(p["ordering"][name]["n"] for p in playoffs),
                "hits": sum(p["ordering"][name]["hits"] for p in playoffs),
            }
            for name in ("tabpfn", "iterative_margin", "committee")
        },
    }


def _pool(cuts: list[dict[str, object]], key: str) -> dict[str, object]:
    pooled: dict[str, object] = {}
    for method in ("tabpfn", "iterative_margin", "committee"):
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


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: backtest or committee."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("backtest", "committee"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    artifact = (
        run_backtest(args.data_dir)
        if args.command == "backtest"
        else run_committee(args.data_dir)
    )
    out = args.out or HERE / f"{args.command}.json"
    out.write_text(json.dumps(artifact, indent=2) + "\n")
    sys.stdout.write(f"wrote {out}\n")


if __name__ == "__main__":
    main()
