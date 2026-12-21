"""Scoring shared by research experiments: the yardstick, not the product.

A scale, a sigma and a win probability all live here rather than in the
product, because the page shows a ranking and none of them can change an
order. An experiment still needs them, since log loss is how it finds out
whether a new order is actually better.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from college_football_rankings.rankings import (
    HOME_FIELD,
    Game,
    split_at_week,
)

if TYPE_CHECKING:
    from collections.abc import Callable

# Margin spread given the spread (Sides & Harvill, arXiv:2212.08116),
# shared by every method anyone scores here.
SIGMA = 15.5


COMMITTEE_DIR = Path(__file__).parent / "decision_model"


def win_probability(spread: float) -> float:
    """Win probability implied by a spread in points."""
    return 0.5 * (1.0 + math.erf(spread / SIGMA / math.sqrt(2.0)))


@dataclass(frozen=True)
class Prediction:
    """One game's predicted home spread and what happened."""

    game_id: str
    spread: float
    margin: int

    @property
    def log_loss(self) -> float:
        """Log loss of this game."""
        p = min(max(win_probability(self.spread), 1e-9), 1 - 1e-9)
        y = 1.0 if self.margin > 0 else 0.0 if self.margin < 0 else 0.5
        return -y * math.log(p) - (1 - y) * math.log(1 - p)


def predict(games: list[Game], ratings: dict[str, float]) -> list[Prediction]:
    """Predict games whose teams both have a rating."""
    return [
        Prediction(
            g.game_id,
            ratings[g.home_team]
            - ratings[g.away_team]
            + (0.0 if g.neutral_site else HOME_FIELD),
            g.home_margin,
        )
        for g in games
        if g.home_team in ratings and g.away_team in ratings
    ]


def metrics(predictions: list[Prediction]) -> dict[str, float]:
    """Log loss, Brier, accuracy and margin MAE."""
    n = len(predictions)
    won = [1.0 if p.margin > 0 else 0.0 if p.margin < 0 else 0.5 for p in predictions]
    return {
        "n": float(n),
        "log_loss": sum(p.log_loss for p in predictions) / n,
        "brier": sum(
            (win_probability(p.spread) - y) ** 2
            for p, y in zip(predictions, won, strict=True)
        )
        / n,
        "accuracy": sum(
            1.0 for p in predictions if p.margin and (p.spread > 0) == (p.margin > 0)
        )
        / n,
        "margin_mae": sum(abs(p.spread - p.margin) for p in predictions) / n,
    }


def nested_scaled_ratings(
    games: list[Game],
    week: int,
    build: Callable[[list[Game]], dict[str, float]],
) -> dict[str, float]:
    """Ratings in points, with the scale fitted only on unseen games.

    Ratings from four weeks before ``week`` get scored on the weeks in
    between, and that scale then touches the cutoff ratings. Fitting it
    in sample sends every method into the future overconfident; an
    earlier backtest did exactly that and manufactured a win.
    """
    earlier, _ = split_at_week(games, week - 4)
    calibration = [
        g for g in games if g.season_type == "regular" and week - 4 < g.week <= week
    ]
    values = build(earlier)

    def loss(scale: float) -> float:
        scaled = {t: scale * v for t, v in values.items()}
        items = predict(calibration, scaled)
        return sum(p.log_loss for p in items) / len(items)

    low, high = 0.0, 200.0
    for _ in range(200):  # golden section
        ratio = (math.sqrt(5) - 1) / 2
        a, b = high - ratio * (high - low), low + ratio * (high - low)
        low, high = (low, b) if loss(a) < loss(b) else (a, high)
    scale = (low + high) / 2
    ratings = {t: scale * v for t, v in build(games).items()}
    mean = sum(ratings.values()) / len(ratings)
    return {t: v - mean for t, v in ratings.items()}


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
