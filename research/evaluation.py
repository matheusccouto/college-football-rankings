"""Scoring helpers shared by research experiments."""

import csv
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from college_football_rankings.rankings import Game, Prediction


COMMITTEE_DIR = Path(__file__).parent / "decision_model"


def positions(values: dict[str, float]) -> dict[str, int]:
    """Rank positions, best first."""
    order = sorted(values, key=lambda team: values[team], reverse=True)
    return {team: position + 1 for position, team in enumerate(order)}


def log_loss_difference(
    first: list[Prediction], second: list[Prediction]
) -> dict[str, float]:
    """Mean log loss difference with a bootstrap interval clustered by game.

    A pooled backtest counts a game once per cutoff before it, so rows
    are not independent and resampling them runs the interval tight.

    Both lists must cover the same games in the same order. An interval
    covering zero means the gap is inside the noise.
    """
    if [item.game_id for item in first] != [item.game_id for item in second]:
        msg = "prediction lists do not cover the same games"
        raise ValueError(msg)
    by_game: dict[str, list[float]] = {}
    for a, b in zip(first, second, strict=True):
        by_game.setdefault(a.game_id, []).append(a.log_loss - b.log_loss)
    clusters = list(by_game.values())
    gaps = np.array([value for cluster in clusters for value in cluster])
    rnd = np.random.default_rng(11)
    means = np.array(
        [
            np.mean(
                [
                    v
                    for i in rnd.integers(0, len(clusters), len(clusters))
                    for v in clusters[i]
                ]
            )
            for _ in range(2000)
        ]
    )
    return {
        "difference": float(gaps.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "n": float(len(gaps)),
    }


def load_committee() -> dict[tuple[int, int], dict[str, int]]:
    """Committee ranks by (season, release week), from the committed CSV."""
    rankings: dict[tuple[int, int], dict[str, int]] = {}
    with (COMMITTEE_DIR / "committee_rankings.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["season"]), int(row["release_week"]))
            rankings.setdefault(key, {})[row["team"]] = int(row["rank"])
    return rankings


def load_playoff_fields() -> dict[int, dict[str, int]]:
    """Playoff seeds by season, as far as the schedule has them."""
    fields: dict[int, dict[str, int]] = {}
    with (COMMITTEE_DIR / "playoff_fields.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            fields.setdefault(int(row["season"]), {})[row["team"]] = int(row["seed"])
    return fields


def ordering_accuracy(
    games: list[Game], better: dict[str, float]
) -> dict[str, float] | None:
    """How often the team with the higher value won, ties in value skipped."""
    scored = [
        g
        for g in games
        if g.home_margin != 0
        and better.get(g.home_team, 0.0) != better.get(g.away_team, 0.0)
    ]
    if not scored:
        return None
    hits = sum(
        1
        for g in scored
        if (better.get(g.home_team, 0.0) > better.get(g.away_team, 0.0))
        == (g.home_margin > 0)
    )
    return {
        "n": float(len(scored)),
        "accuracy": hits / len(scored),
        "hits": float(hits),
    }


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    """Spearman correlation: Pearson over positions re-ranked within the set."""

    def rerank(values: np.ndarray) -> np.ndarray:
        ranks = np.empty(len(values), dtype=float)
        ranks[np.argsort(values)] = np.arange(len(values))
        return ranks

    return float(np.corrcoef(rerank(first), rerank(second))[0, 1])
