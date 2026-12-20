"""Score ratings on games they never saw.

Every method gets the same treatment: a predicted spread in points, home
field worth 2.5 of them, and the same probit link into a win probability.
Baselines that do not naturally live in points get one scale parameter,
fitted by log loss on the games up to the cutoff and nowhere else.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from college_football_rankings.probit import HOME_FIELD, win_probability

if TYPE_CHECKING:
    from college_football_rankings.data import Game

_EPS = 1e-9


@dataclass(frozen=True)
class Prediction:
    """One game's predicted home spread and what actually happened."""

    game_id: str
    spread: float
    margin: int

    @property
    def probability(self) -> float:
        """Home win probability under the shared probit link."""
        return min(max(win_probability(self.spread), _EPS), 1 - _EPS)

    @property
    def home_won(self) -> float:
        """1 for a home win, 0 for an away win, 0.5 for a tie."""
        if self.margin > 0:
            return 1.0
        return 0.0 if self.margin < 0 else 0.5

    @property
    def log_loss(self) -> float:
        """Log loss of this one game."""
        y, p = self.home_won, self.probability
        return -y * math.log(p) - (1 - y) * math.log(1 - p)


def predict(games: list[Game], ratings: dict[str, float]) -> list[Prediction]:
    """Predict games whose teams both have a rating."""
    predictions = []
    for game in games:
        if game.home_team not in ratings or game.away_team not in ratings:
            continue
        home_field = 0.0 if game.neutral_site else HOME_FIELD
        spread = ratings[game.home_team] - ratings[game.away_team] + home_field
        predictions.append(Prediction(game.game_id, spread, game.home_margin))
    return predictions


def metrics(predictions: list[Prediction]) -> dict[str, float]:
    """Log loss, Brier, accuracy and margin MAE."""
    if not predictions:
        msg = "no predictions to score"
        raise ValueError(msg)
    n = len(predictions)
    return {
        "n": float(n),
        "log_loss": sum(item.log_loss for item in predictions) / n,
        "brier": sum((item.probability - item.home_won) ** 2 for item in predictions)
        / n,
        "accuracy": sum(
            1.0
            for item in predictions
            if (item.spread > 0) == (item.margin > 0) and item.margin != 0
        )
        / n,
        "margin_mae": sum(abs(item.spread - item.margin) for item in predictions) / n,
    }


def fit_scale(games: list[Game], values: dict[str, float]) -> float:
    """One scale into points, by log loss on ``games`` alone.

    Golden section search over a wide range. The iterative algorithm lives
    in 0-1 and average margin already lives in points, so the fitted scales
    land in very different places; both are reported.
    """

    def loss(scale: float) -> float:
        ratings = {team: scale * value for team, value in values.items()}
        predictions = predict(games, ratings)
        return sum(item.log_loss for item in predictions) / len(predictions)

    low, high = 0.0, 200.0
    ratio = (math.sqrt(5) - 1) / 2
    inner_low = high - ratio * (high - low)
    inner_high = low + ratio * (high - low)
    for _ in range(200):
        if loss(inner_low) < loss(inner_high):
            high, inner_high = inner_high, inner_low
            inner_low = high - ratio * (high - low)
        else:
            low, inner_low = inner_low, inner_high
            inner_high = low + ratio * (high - low)
    return (low + high) / 2


def scaled_ratings(games: list[Game], values: dict[str, float]) -> dict[str, float]:
    """Baseline values in points, recentered so zero is average."""
    scale = fit_scale(games, values)
    ratings = {team: scale * value for team, value in values.items()}
    mean = sum(ratings.values()) / len(ratings)
    return {team: value - mean for team, value in ratings.items()}


def log_loss_difference(
    first: list[Prediction],
    second: list[Prediction],
    *,
    replicas: int = 2000,
    seed: int = 11,
) -> dict[str, float]:
    """Mean log loss difference with a bootstrap interval over games.

    Both lists must cover the same games in the same order. An interval that
    covers zero means the gap is inside the noise, whatever the point
    estimate says.
    """
    if [item.game_id for item in first] != [item.game_id for item in second]:
        msg = "prediction lists do not cover the same games"
        raise ValueError(msg)
    gaps = np.array(
        [a.log_loss - b.log_loss for a, b in zip(first, second, strict=True)],
    )
    rnd = np.random.default_rng(seed)
    draws = rnd.integers(0, len(gaps), size=(replicas, len(gaps)))
    means = gaps[draws].mean(axis=1)
    return {
        "difference": float(gaps.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "n": float(len(gaps)),
    }
