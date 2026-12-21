"""TabPFN-4 ratings from raw game facts, with no other algorithm upstream.

The model trains in context on real games from earlier seasons. Each
training row describes both teams using only games played before that
week, and its label says whether the first team won. A ranking then asks
the same model about neutral-field pairs at a cutoff and passes the
probabilities through the shared probit bookkeeping.

Raw facts stop at aggregation: records, margins, points, recent form and
the unadjusted records and margins of opponents in their other games.
No iterative rating, Elo, Massey rating or other schedule-strength
adjustment enters the matrix. Deciding what a result is worth is the
model's job, because it is competing with the algorithm that does that
adjustment in the product at the time.
"""

import hashlib
import importlib
import json
import math
import os
from pathlib import Path

import numpy as np

from college_football_rankings.rankings import Game, games_by_team
from research.probit import Fit, Observation, fit

CACHE_DIR = Path(".cache/tabpfn")
SEED = 2026
ROUNDS = 24
MIN_GAMES = 3
BIG_MARGIN = 14.0
FEATURES = (
    "games",
    "win_pct",
    "margin",
    "capped_margin",
    "points_for",
    "points_against",
    "recent_margin",
    "margin_sd",
    "opponent_win_pct",
    "opponent_margin",
    "big_win_pct",
    "big_loss_pct",
)


def _mean(values: list[float], fallback: float = 0.0) -> float:
    return sum(values) / len(values) if values else fallback


def team_features(games: list[Game]) -> dict[str, list[float]]:
    """Raw aggregates for every team in ``games``, in ``FEATURES`` order."""
    by_team = games_by_team(games)
    result = {}
    for team, schedule in by_team.items():
        margins = [float(game.margin_for(team)) for game in schedule]
        points_for = [
            float(game.home_points if game.home_team == team else game.away_points)
            for game in schedule
        ]
        points_against = [
            float(game.away_points if game.home_team == team else game.home_points)
            for game in schedule
        ]
        opponent_wins, opponent_margins = [], []
        for game in schedule:
            opponent = game.opponent_of(team)
            others = [g for g in by_team[opponent] if g.game_id != game.game_id]
            if others:
                opponent_wins.append(
                    _mean([float(g.margin_for(opponent) > 0) for g in others])
                )
                opponent_margins.append(
                    _mean([float(g.margin_for(opponent)) for g in others])
                )
        margin = _mean(margins)
        result[team] = [
            float(len(margins)),
            _mean([float(value > 0) for value in margins]),
            margin,
            _mean([max(-28.0, min(28.0, value)) for value in margins]),
            _mean(points_for),
            _mean(points_against),
            _mean(margins[-3:]),
            math.sqrt(_mean([(value - margin) ** 2 for value in margins])),
            _mean(opponent_wins, 0.5),
            _mean(opponent_margins),
            _mean([float(value >= BIG_MARGIN) for value in margins]),
            _mean([float(value <= -BIG_MARGIN) for value in margins]),
        ]
    return result


def pair_features(
    first: list[float], second: list[float], *, neutral: bool, week: int
) -> list[float]:
    """Differences, a few shared levels, and the setting of the game."""
    return [a - b for a, b in zip(first, second, strict=True)] + [
        (first[2] + second[2]) / 2,
        (first[9] + second[9]) / 2,
        (first[4] + second[5] + first[5] + second[4]) / 4,
        min(first[0], second[0]),
        float(neutral),
        float(week),
    ]


def training_rows(
    seasons: dict[int, list[Game]],
) -> tuple[list[list[float]], list[int]]:
    """One row per real game, built only from games before its week.

    Postseason games see the whole regular season. Both teams need three
    earlier games, so the matrix does not teach the model from records
    that are mostly noise.
    """
    rows: list[list[float]] = []
    labels: list[int] = []
    for games in seasons.values():
        weeks = sorted({g.week for g in games if g.season_type == "regular"})
        for week in [*weeks, max(weeks) + 1]:
            seen = [g for g in games if g.season_type == "regular" and g.week < week]
            targets = [
                g
                for g in games
                if (g.season_type == "regular" and g.week == week)
                or (week > max(weeks) and g.season_type != "regular")
            ]
            if not seen:
                continue
            features = team_features(seen)
            for game in targets:
                if (
                    game.home_team in features
                    and game.away_team in features
                    and features[game.home_team][0] >= MIN_GAMES
                    and features[game.away_team][0] >= MIN_GAMES
                    and game.home_margin
                ):
                    rows.append(
                        pair_features(
                            features[game.home_team],
                            features[game.away_team],
                            neutral=game.neutral_site,
                            week=week,
                        )
                    )
                    labels.append(int(game.home_margin > 0))
    return rows, labels


def round_robin(teams: list[str], rounds: int = ROUNDS) -> list[tuple[str, str]]:
    """Build shuffled round-robin rounds, so every team gets equal work."""
    rnd = np.random.default_rng(SEED)
    order = [teams[i] for i in rnd.permutation(len(teams))]
    if len(order) % 2:
        order.append("")
    pairs: list[tuple[str, str]] = []
    for _ in range(rounds):
        pairs.extend(
            (order[i], order[-1 - i])
            for i in range(len(order) // 2)
            if order[i] and order[-1 - i]
        )
        order = [order[0], order[-1], *order[1:-1]]
    return pairs


def _probabilities(
    training: tuple[list[list[float]], list[int]],
    queries: list[list[float]],
    cache_path: Path,
) -> list[float]:
    digest = hashlib.sha256(json.dumps([training, queries]).encode()).hexdigest()[:16]
    cache_path = cache_path.with_name(f"{cache_path.stem}-{digest}.json")
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if len(cached) == len(queries):
            return [float(value) for value in cached]
    if not os.environ.get("TABPFN_TOKEN", ""):
        msg = "TABPFN_TOKEN is not set and this cut is not in .cache/tabpfn"
        raise RuntimeError(msg)
    client = importlib.import_module("tabpfn_client")
    client.init()
    classifier = client.TabPFNClassifier(model_path="v4_default")
    rows, labels = training
    classifier.fit(np.array(rows), np.array(labels))
    raw = classifier.predict_proba(np.array(queries))
    values = [float(value) for value in raw[:, list(classifier.classes_).index(1)]]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(values) + "\n")
    return values


def _logistic(
    training: tuple[list[list[float]], list[int]], queries: list[list[float]]
) -> list[float]:
    """Plain ridge logistic regression, the free local control."""
    rows, labels = np.array(training[0]), np.array(training[1], dtype=float)
    center, spread = rows.mean(axis=0), rows.std(axis=0) + 1e-9
    design = np.column_stack([np.ones(len(rows)), (rows - center) / spread])
    weights = np.zeros(design.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-design @ weights))
        gradient = design.T @ (p - labels) + np.r_[0.0, weights[1:]]
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + np.diag(
            np.r_[0.0, np.ones(len(weights) - 1)]
        )
        weights -= np.linalg.solve(hessian, gradient)
    query = np.column_stack(
        [np.ones(len(queries)), (np.array(queries) - center) / spread]
    )
    return [float(v) for v in 1 / (1 + np.exp(-query @ weights))]


def rank(
    games: list[Game],
    training_seasons: dict[int, list[Game]],
    cutoff: str,
    week: int,
    *,
    logistic: bool = False,
) -> tuple[Fit, dict[str, int]]:
    """Rate every team in ``games`` from neutral-field TabPFN probabilities."""
    features = team_features(games)
    teams = sorted(features)
    pairs = round_robin(teams)
    ordered = [*pairs, *[(b, a) for a, b in pairs]]
    queries = [
        pair_features(features[a], features[b], neutral=True, week=week + 1)
        for a, b in ordered
    ]
    training = training_rows(training_seasons)
    values = (
        _logistic(training, queries)
        if logistic
        else _probabilities(training, queries, CACHE_DIR / f"{cutoff}.json")
    )
    observations = [
        Observation(a, b, value) for (a, b), value in zip(ordered, values, strict=True)
    ]
    budget = {
        "training_rows": len(training[0]),
        "columns": len(queries[0]),
        "queries": len(queries),
        "cells": (len(training[0]) + len(queries)) * len(queries[0]),
    }
    return fit(teams, observations), budget
