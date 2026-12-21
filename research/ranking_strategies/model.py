"""Competing ranking strategies, from Massey to a full FBS and FCS graph.

The 2020 iterative algorithm is the opponent in this experiment, so it
never appears here: not as a feature, not as a prior, not as an ensemble
ingredient. Classical rating methods compete on equal footing, because
adjusting for schedule strength is what they are. Supervised models see
raw aggregates only, with no rating upstream. Team identity across
seasons appears in exactly one labeled arm, ``program_prior``.
"""

import csv
import gzip
import hashlib
import importlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from college_football_rankings.rankings import (
    HOME_FIELD,
    Game,
    games_by_team,
    load_csv,
    split_at_week,
)
from research.tabpfn.model import team_features

# Frozen winner. A mild cap, a small win bonus, margins deflated a little
# in high-scoring games, and same-conference margins expanded a little,
# because conference games run compressed.
LAMBDA = 1.0
FCS_LAMBDA = 2.0
FCS_PRIOR = -26.0
CAP = 60.0
OTHER_CAP = 45.0
WIN_BONUS = 3.0
TOTAL_ALPHA = 0.25
TYPICAL_TOTAL = 55.0
CONFERENCE_GAME = 1.1
PROGRAM_RHO = 0.9
FULL_REGULAR_SEASON = 20
TOLERANCE = 1e-10
CLOSE = 7.0
FIRST_SUPERVISED = 2016


@dataclass(frozen=True)
class Season:
    """One season: FBS games, games touching FCS, and conference labels."""

    fbs: list[Game]
    crossover: list[Game]  # FBS against FCS
    fcs: list[Game]  # FCS against FCS
    conference: dict[str, str]


def _row_game(row: dict[str, str], season: int) -> Game:
    return Game(
        game_id=row["game_id"],
        season=season,
        week=int(row["week"]),
        season_type=row["season_type"],
        start_date=row["start_date"],
        neutral_site=row["neutral_site"].lower() == "true",
        home_team=row["home_team"],
        away_team=row["away_team"],
        home_points=int(float(row["home_points"])),
        away_points=int(float(row["away_points"])),
    )


def load_season(data_dir: Path, season: int) -> Season:
    """Load one SportsDataverse schedule, keeping FCS games this time."""
    path = data_dir / f"cfb_schedules_{season}.csv.gz"
    with gzip.open(path, "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labels: dict[str, Counter[str]] = defaultdict(Counter)
    crossover, fcs = [], []
    for row in rows:
        if row["completed"].lower() != "true" or not row["home_points"]:
            continue
        divisions = (row["home_division"], row["away_division"])
        for side in ("home", "away"):
            if row[f"{side}_division"] == "fbs" and row[f"{side}_conference"]:
                labels[row[f"{side}_team"]][row[f"{side}_conference"]] += 1
        if set(divisions) == {"fbs", "fcs"}:
            crossover.append(_row_game(row, season))
        elif divisions == ("fcs", "fcs"):
            fcs.append(_row_game(row, season))
    return Season(
        fbs=load_csv(path),
        crossover=crossover,
        fcs=fcs,
        conference={t: c.most_common(1)[0][0] for t, c in labels.items()},
    )


def _through(games: list[Game], week: int) -> list[Game]:
    return [g for g in games if g.season_type == "regular" and g.week <= week]


def _solve(
    nodes: list[str],
    lams: dict[str, float],
    priors: dict[str, float],
    observations: list[tuple[str, str, float, float]],
) -> dict[str, float]:
    """Weighted ridge: each observation says home minus away is about y."""
    index = {t: i for i, t in enumerate(nodes)}
    matrix = np.diag([lams[t] for t in nodes])
    vector = np.array([lams[t] * priors.get(t, 0.0) for t in nodes])
    for home, away, y, weight in observations:
        cols = [index[home], index[away]]
        co = np.array([1.0, -1.0])
        matrix[np.ix_(cols, cols)] += weight * np.outer(co, co)
        vector[cols] += weight * co * y
    values = np.linalg.solve(matrix, vector)
    return {t: float(values[index[t]]) for t in nodes}


def _value(game: Game, cap: float) -> float:
    """Return what a margin is worth, before venue and conference adjustments."""
    margin = game.home_margin
    capped = max(-cap, min(cap, float(margin)))
    bonus = WIN_BONUS * (1 if margin > 0 else -1 if margin < 0 else 0)
    total = max(10, game.home_points + game.away_points)
    return float((capped + bonus) * (TYPICAL_TOTAL / total) ** TOTAL_ALPHA)


def full_graph(
    seasons: dict[int, Season], season: int, week: int, *, program: bool = False
) -> dict[str, float]:
    """Ridge over every FBS and FCS game through ``week``, one graph.

    FCS teams get their own nodes and their own games, so beating a good
    FCS team is not the same observation as beating a bad one. With
    ``program``, each FBS prior mean is most of last season's rating;
    that labeled arm is the only place team identity crosses a season.
    """
    current = seasons[season]
    seen, _ = split_at_week(current.fbs, week)
    teams = sorted(games_by_team(seen))
    crossover = [
        g
        for g in _through(current.crossover, week)
        if {g.home_team, g.away_team} & set(teams)
    ]
    fcs_games = _through(current.fcs, week)
    fcs_teams = sorted(
        {t for g in [*crossover, *fcs_games] for t in (g.home_team, g.away_team)}
        - set(teams)
    )
    priors = dict.fromkeys(fcs_teams, FCS_PRIOR)
    if program and season - 1 in seasons:
        previous = full_graph(seasons, season - 1, FULL_REGULAR_SEASON)
        priors.update({t: PROGRAM_RHO * previous.get(t, 0.0) for t in teams})

    def observation(game: Game, cap: float) -> tuple[str, str, float, float]:
        y = _value(game, cap)
        home_conf = current.conference.get(game.home_team)
        if home_conf is not None and home_conf == current.conference.get(
            game.away_team
        ):
            y *= CONFERENCE_GAME
        return (
            game.home_team,
            game.away_team,
            y - (0.0 if game.neutral_site else HOME_FIELD),
            1.0,
        )

    ratings = _solve(
        [*teams, *fcs_teams],
        {**dict.fromkeys(teams, LAMBDA), **dict.fromkeys(fcs_teams, FCS_LAMBDA)},
        priors,
        [observation(g, CAP) for g in seen]
        + [observation(g, OTHER_CAP) for g in [*crossover, *fcs_games]],
    )
    return {t: ratings[t] for t in teams}


def ridge_fbs(
    seasons: dict[int, Season], season: int, week: int, *, lam: float = 1.0
) -> dict[str, float]:
    """Plain ridge on raw FBS margins; tiny ``lam`` gives Massey."""
    seen, _ = split_at_week(seasons[season].fbs, week)
    teams = sorted(games_by_team(seen))
    return _solve(
        teams,
        dict.fromkeys(teams, lam),
        {},
        [
            (
                g.home_team,
                g.away_team,
                g.home_margin - (0.0 if g.neutral_site else HOME_FIELD),
                1.0,
            )
            for g in seen
        ],
    )


def colley(seasons: dict[int, Season], season: int, week: int) -> dict[str, float]:
    """Solve the Colley matrix: wins and losses, no margins anywhere."""
    seen, _ = split_at_week(seasons[season].fbs, week)
    teams = sorted(games_by_team(seen))
    index = {t: i for i, t in enumerate(teams)}
    matrix = np.eye(len(teams)) * 2
    vector = np.ones(len(teams))
    for game in seen:
        i, j = index[game.home_team], index[game.away_team]
        matrix[i, i] += 1
        matrix[j, j] += 1
        matrix[i, j] -= 1
        matrix[j, i] -= 1
        vector[i] += 0.5 if game.home_margin > 0 else -0.5
        vector[j] += 0.5 if game.home_margin < 0 else -0.5
    values = np.linalg.solve(matrix, vector)
    return {t: float(values[index[t]]) for t in teams}


def bradley_terry(
    seasons: dict[int, Season], season: int, week: int
) -> dict[str, float]:
    """Logistic Bradley-Terry with a ridge prior, by Newton steps."""
    seen, _ = split_at_week(seasons[season].fbs, week)
    teams = sorted(games_by_team(seen))
    index = {t: i for i, t in enumerate(teams)}
    home = np.array([index[g.home_team] for g in seen])
    away = np.array([index[g.away_team] for g in seen])
    won = np.array([1.0 if g.home_margin > 0 else 0.0 for g in seen])
    offset = np.array([0.0 if g.neutral_site else HOME_FIELD / 9.0 for g in seen])
    lam, values = 0.1, np.zeros(len(teams))
    for _ in range(50):
        p = 1 / (1 + np.exp(-(values[home] - values[away] + offset)))
        residual, curvature = p - won, p * (1 - p)
        gradient = lam * values
        np.add.at(gradient, home, residual)
        np.add.at(gradient, away, -residual)
        hessian = np.diag(np.full(len(teams), lam))
        for rows, cols, sign in (
            (home, home, 1),
            (away, away, 1),
            (home, away, -1),
            (away, home, -1),
        ):
            np.add.at(hessian, (rows, cols), sign * curvature)
        step = np.linalg.solve(hessian, gradient)
        values -= step
        if float(np.max(np.abs(step))) < TOLERANCE:
            break
    return {t: float(values[index[t]] * 9) for t in teams}


def elo(seasons: dict[int, Season], season: int, week: int) -> dict[str, float]:
    """Sequential Elo with a FiveThirtyEight-style margin multiplier."""
    seen, _ = split_at_week(seasons[season].fbs, week)
    ratings: dict[str, float] = defaultdict(float)
    for game in sorted(seen, key=lambda g: (g.week, g.start_date)):
        gap = ratings[game.home_team] - ratings[game.away_team]
        expected = 1 / (1 + 10 ** (-(gap + (0 if game.neutral_site else 65)) / 400))
        multiplier = (
            math.log(abs(game.home_margin) + 1) * 2.2 / (abs(gap) * 0.001 + 2.2)
        )
        move = 20 * multiplier * ((1.0 if game.home_margin > 0 else 0.0) - expected)
        ratings[game.home_team] += move
        ratings[game.away_team] -= move
    return {t: ratings[t] / 25 for t in games_by_team(seen)}


def kalman(seasons: dict[int, Season], season: int, week: int) -> dict[str, float]:
    """Exact Gaussian random walk: a rating per team-week, read at the cut."""
    seen, _ = split_at_week(seasons[season].fbs, week)
    teams = sorted(games_by_team(seen))
    index = {t: i for i, t in enumerate(teams)}
    span = week + 1
    matrix = np.zeros((len(teams) * span, len(teams) * span))
    vector = np.zeros(len(teams) * span)

    def node(team: str, at: int) -> int:
        return index[team] * span + at

    for team in teams:
        matrix[node(team, 0), node(team, 0)] += 1.0
        for at in range(1, span):
            cols = [node(team, at), node(team, at - 1)]
            co = np.array([1.0, -1.0])
            matrix[np.ix_(cols, cols)] += 100.0 * np.outer(
                co, co
            )  # walk var 0.01 games
    for game in seen:
        cols = [
            node(game.home_team, min(game.week, week)),
            node(game.away_team, min(game.week, week)),
        ]
        co = np.array([1.0, -1.0])
        matrix[np.ix_(cols, cols)] += np.outer(co, co)
        vector[cols] += co * (
            game.home_margin - (0.0 if game.neutral_site else HOME_FIELD)
        )
    values = np.linalg.solve(matrix, vector)
    return {t: float(values[node(t, week)]) for t in teams}


def offense_defense(
    seasons: dict[int, Season], season: int, week: int
) -> dict[str, float]:
    """Points for and against as separate skills; rating is their sum."""
    seen, _ = split_at_week(seasons[season].fbs, week)
    teams = sorted(games_by_team(seen))
    index = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    matrix = np.diag(np.r_[np.full(2 * n, 2.0), 0.001])
    vector = np.zeros(2 * n + 1)
    vector[-1] = 0.028
    for game in seen:
        half = 0.0 if game.neutral_site else HOME_FIELD / 2
        for points, off, dfn, adj in (
            (game.home_points, index[game.home_team], n + index[game.away_team], half),
            (game.away_points, index[game.away_team], n + index[game.home_team], -half),
        ):
            cols = [off, dfn, 2 * n]
            co = np.array([1.0, -1.0, 1.0])
            matrix[np.ix_(cols, cols)] += np.outer(co, co)
            vector[cols] += co * (min(points, 45) - adj)
    values = np.linalg.solve(matrix, vector)
    return {t: float(values[index[t]] + values[n + index[t]]) for t in teams}


def _mean(values: list[float], fallback: float = 0.0) -> float:
    return sum(values) / len(values) if values else fallback


def supervised_features(current: Season, week: int) -> dict[str, list[float]]:
    """Raw aggregates: the TabPFN set plus two-hop context, form and FCS."""
    seen, _ = split_at_week(current.fbs, week)
    base, by_team = team_features(seen), games_by_team(seen)
    fcs_by: dict[str, list[float]] = defaultdict(list)
    for game in _through(current.crossover, week):
        team = game.home_team if game.home_team in by_team else game.away_team
        if team in by_team:
            fcs_by[team].append(max(-45.0, min(45.0, float(game.margin_for(team)))))
    result = {}
    for team, schedule in by_team.items():
        hop2_margins, hop2_wins, opponent_capped = [], [], []
        for game in schedule:
            opponent = game.opponent_of(team)
            others = [g for g in by_team[opponent] if g.game_id != game.game_id]
            if others:
                opponent_capped.append(
                    _mean(
                        [
                            max(-45.0, min(45.0, float(g.margin_for(opponent))))
                            for g in others
                        ]
                    )
                )
            for second in others:
                far = second.opponent_of(opponent)
                rest = (
                    [g for g in by_team[far] if g.game_id != second.game_id]
                    if far != team
                    else []
                )
                if rest:
                    hop2_margins.append(_mean([float(g.margin_for(far)) for g in rest]))
                    hop2_wins.append(
                        _mean([float(g.margin_for(far) > 0) for g in rest])
                    )
        margins = [float(g.margin_for(team)) for g in schedule]
        weights = [0.9 ** (week - g.week) for g in schedule]
        result[team] = base[team] + [
            _mean(hop2_wins, 0.5),
            _mean(hop2_margins),
            sum(a * b for a, b in zip(weights, margins, strict=True)) / sum(weights),
            _mean([float(g.home_points + g.away_points) for g in schedule]),
            _mean(
                [max(-45.0, min(45.0, m)) + 3 * (1 if m > 0 else -1) for m in margins]
            ),
            _mean(opponent_capped),
            _mean(fcs_by[team], 25.0),
            float(len(fcs_by[team])),
            _mean([float(abs(m) <= CLOSE) for m in margins]),
        ]
    return result


@dataclass(frozen=True)
class SupervisedData:
    """The frozen supervised design for one cutoff, estimator not included."""

    rows: np.ndarray
    targets: np.ndarray
    teams: list[str]
    queries: np.ndarray


def supervised_data(
    seasons: dict[int, Season], season: int, week: int
) -> SupervisedData | None:
    """Build the best supervised design found in the exploration.

    Training rows are later games of historical cutoffs near ``week`` in
    strictly earlier seasons, which is the frozen-ranking task itself
    rather than next-game prediction. Each row is the difference of two
    raw team states, plus whether the game had a home team and the cutoff
    week; the target is the margin, capped at 45. The query for a team
    puts it against the mean team on a neutral field, so one predicted
    margin per team is the ranking. Rows and queries arrive standardized
    with the training center and spread, exactly as the ridge control
    consumed them, because the estimator is the only thing that may vary
    between the supervised arms.
    """
    if season < FIRST_SUPERVISED:  # too little history to train on
        return None
    rows, targets = [], []
    for past in range(2014, season):
        for at in (week - 2, week, week + 2):
            features = supervised_features(seasons[past], at)
            seen, later = split_at_week(seasons[past].fbs, at)
            known = set(games_by_team(seen))
            for game in later:
                if {game.home_team, game.away_team} <= known and game.home_margin:
                    rows.append(
                        [
                            a - b
                            for a, b in zip(
                                features[game.home_team],
                                features[game.away_team],
                                strict=True,
                            )
                        ]
                        + [0.0 if game.neutral_site else 1.0, float(at)]
                    )
                    targets.append(max(-45.0, min(45.0, float(game.home_margin))))
    raw = np.array(rows)
    center, spread = raw.mean(0), raw.std(0) + 1e-9
    current = supervised_features(seasons[season], week)
    teams = sorted(current)
    mean_team = np.mean([current[t] for t in teams], axis=0)
    queries = np.array(
        [[*(np.array(current[t]) - mean_team), 0.0, float(week)] for t in teams]
    )
    return SupervisedData(
        rows=(raw - center) / spread,
        targets=np.array(targets),
        teams=teams,
        queries=(queries - center) / spread,
    )


def _ridge(data: SupervisedData) -> np.ndarray:
    """Ridge regression with an intercept, the original supervised control."""
    design = np.column_stack([np.ones(len(data.rows)), data.rows])
    penalty = 10.0 * np.diag(np.r_[0.0, np.ones(design.shape[1] - 1)])
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ data.targets)
    return np.column_stack([np.ones(len(data.teams)), data.queries]) @ weights


def _perpetual(data: SupervisedData) -> np.ndarray:
    """PerpetualBooster as the spi-benchmark ran it: budget 1.0, no tuning.

    The objective is the only adaptation the margin target forces, from
    that project's log loss to squared loss here.
    """
    booster = importlib.import_module("perpetual").PerpetualBooster(
        objective="SquaredLoss", budget=1.0
    )
    booster.fit(data.rows, data.targets)
    return np.asarray(booster.predict(data.queries), dtype=float)


def _tabpfn(data: SupervisedData, cutoff: str) -> np.ndarray:
    """Hosted TabPFN-4 regression, defaults untouched, answers cached."""
    digest = hashlib.sha256(
        json.dumps(
            [data.rows.tolist(), data.targets.tolist(), data.queries.tolist()]
        ).encode()
    ).hexdigest()[:16]
    cache = Path(".cache/ranking_strategies") / f"tabpfn-{cutoff}-{digest}.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        if len(cached) == len(data.teams):
            return np.array(cached, dtype=float)
    if not os.environ.get("TABPFN_TOKEN", ""):
        msg = "TABPFN_TOKEN is not set and this cut is not in .cache/ranking_strategies"
        raise RuntimeError(msg)
    client = importlib.import_module("tabpfn_client")
    client.init()
    regressor = client.TabPFNRegressor(model_path="v4_default")
    regressor.fit(data.rows, data.targets)
    values = np.asarray(regressor.predict(data.queries), dtype=float)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(values.tolist()) + "\n")
    return values


def supervised_margin(
    seasons: dict[int, Season], season: int, week: int, estimator: str = "ridge"
) -> dict[str, float] | None:
    """Rate teams from the frozen supervised design, one estimator at a time.

    ``ridge`` is the control that won the supervised family in the
    exploration. ``tabpfn`` and ``perpetual`` see the identical rows,
    targets and queries, minus the intercept column neither library
    wants, so any difference between the three is the estimator and
    nothing else.
    """
    data = supervised_data(seasons, season, week)
    if data is None:
        return None
    if estimator == "ridge":
        values = _ridge(data)
    elif estimator == "perpetual":
        values = _perpetual(data)
    elif estimator == "tabpfn":
        values = _tabpfn(data, f"{season}-w{week}")
    else:
        msg = f"unknown estimator {estimator!r}"
        raise ValueError(msg)
    return {t: float(v) for t, v in zip(data.teams, values, strict=True)}
