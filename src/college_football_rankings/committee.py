"""Compare the Power Index with the playoff selection committee.

The committee is not ground truth. It ranks resume and deservingness, the
Power Index ranks predictive strength, and disagreeing with it is not an
error by definition. So this asks two separate questions and lets neither
stand in for the other.

Where do we disagree, and by how much? Each ranking here uses only games
played before a specific committee release. A release labelled week ``W``
came out after regular-season week ``W - 1``, so the cutoff matches it
exactly. The committee publishes a top 25 and nothing else, so everyone
below it is censored rather than tied for 26th.

Who reads the future better? All three methods face the games played after
the release, on common ground: how often the better-ranked team won. The
committee gives an order and no probabilities, so log loss against it
would mean inventing a conversion. Ordering accuracy answers the question
without that invention.

Committee rankings never enter the prompt or any model input. They are a
yardstick here, not a feature. The committed CSVs come from the
SportsDataverse ``cfb_poll_analytics`` release (CC-BY, upstream ESPN) and
the playoff seeds in its schedules.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import cast

import numpy as np

from college_football_rankings import iterative
from college_football_rankings.data import Game, load_csv, split_at_week
from college_football_rankings.ranking import rank

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
# (season, regular-season week the ranking may see). The committee release
# is the following week. Mid-November and final for 2024 and 2025, final
# only for 2026, whose postseason is still being played.
CUTS = ((2024, 12), (2024, 15), (2025, 12), (2025, 15), (2026, 14))
FINAL_WEEKS = {2024: 15, 2025: 15, 2026: 14}
TOP_25 = 25
PLAYOFF_SIZE = 12
BYES = 4
CURRENT_SEASON = 2026


def load_committee() -> dict[tuple[int, int], dict[str, int]]:
    """Committee ranks by (season, release week)."""
    rankings: dict[tuple[int, int], dict[str, int]] = {}
    with (ARTIFACTS / "committee_rankings.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["season"]), int(row["release_week"]))
            rankings.setdefault(key, {})[row["team"]] = int(row["rank"])
    return rankings


def load_playoff_fields() -> dict[int, dict[str, int]]:
    """Playoff seeds by season, as far as the schedule has them."""
    fields: dict[int, dict[str, int]] = {}
    with (ARTIFACTS / "playoff_fields.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            fields.setdefault(int(row["season"]), {})[row["team"]] = int(row["seed"])
    return fields


def _positions(values: dict[str, float]) -> dict[str, int]:
    order = sorted(values, key=lambda team: values[team], reverse=True)
    return {team: position + 1 for position, team in enumerate(order)}


def _ordering_accuracy(
    games: list[Game],
    better: dict[str, float],
) -> dict[str, float] | None:
    """How often the team with the higher value won, ties in value skipped."""
    scored = [
        game
        for game in games
        if game.home_margin != 0
        and better.get(game.home_team, 0.0) != better.get(game.away_team, 0.0)
    ]
    if not scored:
        return None
    hits = sum(
        1
        for game in scored
        if (better.get(game.home_team, 0.0) > better.get(game.away_team, 0.0))
        == (game.home_margin > 0)
    )
    return {
        "n": float(len(scored)),
        "accuracy": hits / len(scored),
        "hits": float(hits),
    }


def _spearman(first: np.ndarray, second: np.ndarray) -> float:
    """Spearman correlation: Pearson over positions re-ranked within the set."""

    def rerank(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values)
        ranks = np.empty(len(values), dtype=float)
        ranks[order] = np.arange(len(values))
        return ranks

    return float(np.corrcoef(rerank(first), rerank(second))[0, 1])


def compare_cut(
    games: list[Game],
    season: int,
    week: int,
    committee: dict[str, int],
    playoff: dict[str, int],
) -> dict[str, object]:
    """One committee release against a ranking frozen the day before it."""
    seen, later = split_at_week(games, week)
    result = rank(seen, "google/gemini-decision-2", f"{season}-w{week}")
    ours = _positions(result.fit.ratings)
    # Raw iterative values on purpose: ordering accuracy never touches a
    # scale, so the nested baseline scale has nothing to do here.
    iterative_values = iterative.power(seen, consider_margin=True, random_state=0)

    ranked = [team for team in committee if team in ours]
    committee_order = np.array([committee[team] for team in ranked], dtype=float)
    our_order = np.array([ours[team] for team in ranked], dtype=float)
    disagreements = sorted(
        (
            {
                "team": team,
                "committee": committee[team],
                "ours": ours[team],
                "gap": ours[team] - committee[team],
            }
            for team in ranked
        ),
        key=lambda row: abs(int(row["gap"])),
        reverse=True,
    )
    our_top25 = {team for team, position in ours.items() if position <= TOP_25}

    # Higher is better for every method, so committee rank flips sign and
    # an unranked team sits below every ranked one.
    methods = {
        "decision": result.fit.ratings,
        "iterative_margin": iterative_values,
        "committee": {team: -float(committee.get(team, 999)) for team in ours},
    }
    both = [
        game
        for game in later
        if game.home_team in committee and game.away_team in committee
    ]
    either = [
        game
        for game in later
        if game.home_team in committee or game.away_team in committee
    ]
    cut: dict[str, object] = {
        "season": season,
        "games_through_week": week,
        "committee_release_week": week + 1,
        "games_seen": len(seen),
        "games_after": len(later),
        "top25_overlap": len(our_top25 & set(committee)),
        "rank_correlation_ranked": _spearman(committee_order, our_order),
        "mean_displacement": float(np.mean(np.abs(our_order - committee_order))),
        "disagreements": disagreements[:6],
        "ours_top25_unranked_by_committee": sorted(
            ({"team": team, "ours": ours[team]} for team in our_top25 - set(committee)),
            key=lambda row: int(row["ours"]),
        ),
        "future_both_ranked": {
            name: _ordering_accuracy(both, values) for name, values in methods.items()
        },
        "future_either_ranked": {
            name: _ordering_accuracy(either, values) for name, values in methods.items()
        },
        "our_top12": [
            team for team, _ in sorted(ours.items(), key=lambda item: item[1])[:12]
        ],
    }
    if week == FINAL_WEEKS[season]:
        field = set(playoff)
        if len(field) < PLAYOFF_SIZE:  # byes not yet scheduled
            field |= {team for team, rank_ in committee.items() if rank_ <= BYES}
        cut["playoff_field"] = sorted(field)
        cut["playoff_in_our_top12"] = len(field & set(cut["our_top12"]))
        cut["playoff_our_positions"] = {team: ours.get(team) for team in sorted(field)}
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


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "committee.json")
    args = parser.parse_args(argv)

    committee = load_committee()
    fields = load_playoff_fields()
    cuts = []
    for season, week in CUTS:
        games = load_csv(args.data_dir / f"cfb_schedules_{season}.csv.gz")
        cut = compare_cut(
            games,
            season,
            week,
            committee[season, week + 1],
            fields.get(season, {}),
        )
        cuts.append(cut)
        sys.stdout.write(
            f"{season} through w{week}: overlap {cut['top25_overlap']}/25\n"
        )
        sys.stdout.flush()
    finished = [cut for cut in cuts if cut["season"] != CURRENT_SEASON]
    artifact = {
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
    args.out.write_text(json.dumps(artifact, indent=2) + "\n")
    sys.stdout.write(f"wrote {args.out}\n")


if __name__ == "__main__":
    main()
