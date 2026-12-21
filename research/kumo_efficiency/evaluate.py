"""Score methods on the declared cuts, with scales from earlier seasons only.

Development is weeks 8 and 12 of 2010-2017, and every design choice
happens there. Confirmation is the same weeks of 2018, 2019, 2021, 2022
and 2023, run once with the design frozen. 2020 is never an evaluation
or calibration cutoff, 2024/25 cannot even load, and each method gets
one scalar fitted only on same-week cutoffs of strictly earlier seasons
that the method itself can rate.
"""

import math
from collections.abc import Callable

import numpy as np

from college_football_rankings.rankings import (
    HOME_FIELD,
    Game,
)
from research.evaluation import (
    Prediction,
    log_loss_difference,
    metrics,
    predict,
)
from research.kumo_efficiency.model import (
    Data,
    Design,
    Table,
    logistic_predict,
    ratings_from_margins,
    ratings_from_probabilities,
    ridge_predict,
    table,
)
from research.ranking_strategies.evaluate import scored_games
from research.ranking_strategies.model import full_graph

DEVELOPMENT = tuple((s, w) for s in range(2010, 2018) for w in (8, 12))
CONFIRMATION = tuple((s, w) for s in (2018, 2019, 2021, 2022, 2023) for w in (8, 12))
SKIPPED = 2020

Ratings = dict[str, float]
Builder = Callable[[int, int], Ratings]


class Method:
    """Raw ratings per cutoff, plus a scale fitted only on earlier seasons."""

    def __init__(self, data: Data, build: Builder, first_rateable: int) -> None:
        """Remember the data, the builder and the first season it can rate."""
        self.data = data
        self.build = build
        self.first_rateable = first_rateable
        self.cache: dict[tuple[int, int], Ratings] = {}
        self.scales: dict[tuple[int, int], float] = {}

    def games(self, season: int, week: int) -> list[Game]:
        """Return the games this cut gets scored on, the same for every method."""
        return scored_games(self.data.seasons, season, week)

    def raw(self, season: int, week: int) -> Ratings:
        """Return unscaled ratings, computed once per cutoff."""
        if (season, week) not in self.cache:
            self.cache[season, week] = self.build(season, week)
        return self.cache[season, week]

    def scale(self, season: int, week: int) -> float:
        """Return one scalar minimizing log loss on earlier same-week cuts.

        A method with no earlier same-week cut keeps scale 1, because its
        ratings already arrive in points and inventing a scale from the
        current season would be the calibration leak earlier experiments
        caught.
        """
        if (season, week) in self.scales:
            return self.scales[season, week]
        history = [
            (self.games(past, week), self.raw(past, week))
            for past in range(self.first_rateable, season)
            if past != SKIPPED
        ]
        if not history:
            self.scales[season, week] = 1.0
            return 1.0

        spreads = [
            (
                values[game.home_team] - values[game.away_team],
                0.0 if game.neutral_site else HOME_FIELD,
                game.home_margin,
            )
            for games, values in history
            for game in games
            if game.home_team in values and game.away_team in values
        ]

        def loss(scale: float) -> float:
            return sum(
                Prediction("", scale * gap + venue, margin).log_loss
                for gap, venue, margin in spreads
            ) / len(spreads)

        low, high = 0.0, 3.0
        for _ in range(60):  # golden section
            ratio = (math.sqrt(5) - 1) / 2
            a, b = high - ratio * (high - low), low + ratio * (high - low)
            low, high = (low, b) if loss(a) < loss(b) else (a, high)
        self.scales[season, week] = (low + high) / 2
        return self.scales[season, week]

    def ratings(self, season: int, week: int) -> Ratings:
        """Return calibrated ratings in points, centered on an average team."""
        values = self.raw(season, week)
        scale = self.scale(season, week)
        mean = float(np.mean(list(values.values())))
        return {t: scale * (v - mean) for t, v in values.items()}

    def predictions(self, cuts: tuple[tuple[int, int], ...]) -> list[Prediction]:
        """Return pooled predictions over cuts, in cut order."""
        return [
            item
            for season, week in cuts
            for item in predict(self.games(season, week), self.ratings(season, week))
        ]


def summarize(method: Method, cuts: tuple[tuple[int, int], ...]) -> dict[str, object]:
    """Pooled, per-week, per-season and per-cut metrics for one method."""
    per_cut = {}
    pooled = []
    for season, week in cuts:
        items = predict(method.games(season, week), method.ratings(season, week))
        per_cut[f"{season}-w{week}"] = metrics(items)
        pooled.extend(items)

    def group(key: Callable[[int, int], str]) -> dict[str, object]:
        buckets: dict[str, list[Prediction]] = {}
        for season, week in cuts:
            buckets.setdefault(key(season, week), []).extend(
                predict(method.games(season, week), method.ratings(season, week))
            )
        return {name: metrics(items) for name, items in sorted(buckets.items())}

    return {
        "pooled": metrics(pooled),
        "by_week": group(lambda _s, w: f"w{w}"),
        "by_season": group(lambda s, _w: str(s)),
        "cuts": per_cut,
        "scales": {f"{s}-w{w}": method.scale(s, w) for s, w in cuts},
    }


def graph_method(data: Data, *, program: bool = False) -> Method:
    """Return the frontier graph, or its labeled program-prior arm.

    Both rate 2006 onward, since the schedules reach back that far with a
    closing FCS graph. The graph's constants were selected on 2018-2023,
    so it enters confirmation with a selection advantage on those exact
    seasons; the README carries that caveat beside the numbers.
    """
    return Method(
        data, lambda s, w: full_graph(data.seasons, s, w, program=program), 2006
    )


Predictor = Callable[[Design, int, int, Table], np.ndarray]


def design_method(
    data: Data, design: Design, predictor: Predictor | None = None
) -> Method:
    """Return a method that builds the design's table and calls one estimator.

    Without a predictor the estimator is the local control that matches
    the target: ridge regression for margins, ridge logistic for wins.
    Kumo arrives through ``predictor`` and sees the identical table.
    """

    def build(season: int, week: int) -> Ratings:
        built = table(data, design, season, week)
        if predictor is not None:
            values = predictor(design, season, week, built)
        elif design.target == "win":
            values = logistic_predict(built)
        else:
            values = ridge_predict(built)
        if design.target == "win":
            return ratings_from_probabilities(built, np.asarray(values, dtype=float))
        return ratings_from_margins(built, np.asarray(values, dtype=float))

    return Method(data, build, design.first_training + 1)


def compare(
    method: Method, reference: Method, cuts: tuple[tuple[int, int], ...]
) -> dict[str, float]:
    """Return the game-clustered log loss difference against a reference."""
    return log_loss_difference(method.predictions(cuts), reference.predictions(cuts))
