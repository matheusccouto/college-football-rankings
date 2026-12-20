"""Two frozen ways to ask TabPFN to beat the full graph, plus their controls.

The graph in ``research.ranking_strategies`` is the opponent here, so this
module imports it rather than copying it.
The pure arm gives TabPFN no rating at all: games go into the context with
anonymous team IDs, and the model has to infer team strength from that
context itself.
The hybrid arm starts from the graph and asks TabPFN for a correction,
trained on the residuals of historical cutoffs.
Each arm ships with the cheap local control that decides how to read it,
because a TabPFN number without the numpy number on the same rows proves
very little.

Both designs froze in December 2026, when the monthly Prior Labs limit
stopped the round before its confirmation and test cuts.
Cache labels and digests still match the scratch runs on purpose, so the
development answers are cache hits and nobody pays for them twice.
A cache miss without ``TABPFN_TOKEN`` raises instead of calling anything.
"""

import hashlib
import importlib
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from college_football_rankings.rankings import (
    HOME_FIELD,
    Game,
    games_by_team,
    split_at_week,
    win_probability,
)
from research.ranking_strategies.evaluate import Method, scored_games
from research.ranking_strategies.model import (
    FCS_LAMBDA,
    LAMBDA,
    Season,
    full_graph,
    supervised_features,
)
from research.tabpfn.model import round_robin

if TYPE_CHECKING:
    from pathlib import Path

FIRST_SEASON = 2014
CAP = 45.0
CUTS = (8, 12)

# The pure design. Two whole earlier seasons teach the prior, 2020 stays
# out of the context, and twelve round-robin rounds get asked both ways.
PURE_ROUNDS = 12
PAST_SEASONS = 2
SKIPPED = 2020
SEED = 20261220

# The hybrid design. Training starts in 2015, since 2014 has no earlier
# season to calibrate the graph scale. TabPFN barely shrinks a label that
# is mostly noise, so its correction gets multiplied by a quarter; the
# ridge control shrinks through its penalty and keeps alpha 1.
FIRST_TRAINING = 2015
HYBRID_ROUNDS = 8
TABPFN_ALPHA = 0.25
RIDGE_LAMBDA = 3000.0
CLOSE = 7
DIAGNOSTICS = (
    "games",
    "post_sd",
    "resid_mean",
    "resid_recent",
    "resid_sd",
    "wins_minus_exp",
    "opp_mean",
    "pace",
    "close_share",
    "home_share",
    "sup_diff",
)


@dataclass(frozen=True)
class Call:
    """One TabPFN request and what it would cost cold."""

    label: str
    training_rows: int
    queries: int
    columns: int
    cells: int
    from_cache: bool


@dataclass(frozen=True)
class Matrix:
    """Training rows, targets and queries for one estimator call."""

    rows: np.ndarray
    targets: np.ndarray
    queries: np.ndarray


@dataclass
class TabPFN:
    """Hosted TabPFN regression, cached by input hash, cells ledgered."""

    cache_dir: Path
    calls: list[Call] = field(default_factory=list)

    def predict(
        self,
        label: str,
        digest: str,
        matrix: Matrix,
        categorical: list[int] | None = None,
    ) -> np.ndarray:
        """Return cached answers, or make one call and cache what it says."""
        rows, queries = matrix.rows, matrix.queries
        cells = int((len(rows) + len(queries)) * rows.shape[1])
        path = self.cache_dir / f"{label}-{digest}.json"
        self.calls.append(
            Call(
                label=label,
                training_rows=len(rows),
                queries=len(queries),
                columns=int(rows.shape[1]),
                cells=cells,
                from_cache=path.exists(),
            )
        )
        if path.exists():
            return np.array(json.loads(path.read_text()), dtype=float)
        if not os.environ.get("TABPFN_TOKEN", ""):
            msg = (
                f"TABPFN_TOKEN is not set and {label} is not in {self.cache_dir}; "
                "refusing to call the API"
            )
            raise RuntimeError(msg)
        sys.stdout.write(
            f"API call {label}: train={len(rows)} queries={len(queries)} "
            f"cols={rows.shape[1]} cells={cells}\n"
        )
        client = importlib.import_module("tabpfn_client")
        client.init()
        regressor = (
            client.TabPFNRegressor(categorical_features_indices=categorical)
            if categorical is not None
            else client.TabPFNRegressor()
        )
        regressor.fit(rows, matrix.targets)
        values = np.asarray(regressor.predict(queries), dtype=float)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values.tolist()) + "\n")
        return values


def least_squares_ratings(
    teams: list[str],
    pairs: list[tuple[str, str]],
    margins: np.ndarray,
    lam: float = 1e-6,
    *,
    center: bool = True,
) -> dict[str, float]:
    """Ratings from pair margins, where each margin says first minus second."""
    index = {t: i for i, t in enumerate(teams)}
    design = np.zeros((len(pairs), len(teams)))
    for row, (first, second) in enumerate(pairs):
        design[row, index[first]], design[row, index[second]] = 1.0, -1.0
    values = np.linalg.solve(
        design.T @ design + lam * np.eye(len(teams)), design.T @ margins
    )
    if center:
        values -= values.mean()
    return {t: float(values[index[t]]) for t in teams}


def _through(games: list[Game], week: int) -> list[Game]:
    return [g for g in games if g.season_type == "regular" and g.week <= week]


def _season_games(current: Season, week: int | None) -> tuple[list[str], list[Game]]:
    """FBS teams and the FBS, crossover and FCS regular-season games to show.

    ``week=None`` means the whole regular season, which is how past
    seasons enter the pure context.
    """
    limit = 99 if week is None else week
    seen = [g for g in current.fbs if g.season_type == "regular" and g.week <= limit]
    games = seen + _through(current.crossover, limit) + _through(current.fcs, limit)
    return sorted(games_by_team(seen)), games


# --- the pure arm -----------------------------------------------------------


@dataclass(frozen=True)
class _Block:
    """One season inside the pure context, with its own anonymous IDs."""

    slot: int
    current: Season
    fbs: set[str]
    games: list[Game]
    ids: dict[str, int]


@dataclass(frozen=True)
class PureData:
    """The frozen pure design for one cutoff."""

    teams: list[str]
    matrix: Matrix
    pairs: list[tuple[str, str]]


def pure_data(seasons: dict[int, Season], season: int, week: int) -> PureData:
    """Build the context and the neutral queries for one cutoff.

    Each game through the cut becomes one context row, plus its swapped
    twin: anonymous categorical IDs for both teams (FBS and FCS in one
    graph), a season slot, venue, a same-conference flag, the week and
    both divisions.
    The target is the margin capped at 45 points, deliberately not the
    graph's transform, because a conditional mean of transformed margins
    would not be a spread in points.

    Two whole earlier seasons ride along, with disjoint IDs and their own
    season slots, so identity never crosses a season.
    Their only job is the prior: how spread out team strength is, where
    FCS teams sit, what home field is worth, how noisy a margin is.
    2020 never enters, because its broken schedule would teach the wrong
    prior.
    Queries are neutral-field round-robin pairs of real FBS teams, asked
    in both directions, with the same-conference flag off so conference
    compression in the context does not bend the ratings.
    """
    rng = np.random.default_rng(SEED + season)
    earlier = [s for s in range(FIRST_SEASON, season) if s != SKIPPED][-PAST_SEASONS:]
    blocks, offset = [], 0
    for slot, (at_season, at) in enumerate(
        [(s, None) for s in earlier] + [(season, week)]
    ):
        current = seasons[at_season]
        fbs, games = _season_games(current, at)
        teams = sorted({t for g in games for t in (g.home_team, g.away_team)})
        perm = rng.permutation(len(teams))
        ids = {t: int(offset + perm[i]) for i, t in enumerate(teams)}
        offset += len(teams)
        blocks.append(_Block(slot, current, set(fbs), games, ids))

    def row(
        block: _Block, pair: tuple[str, str], venue: float, same: float, wk: float
    ) -> list[float]:
        first, second = pair
        return [
            float(block.ids[first]),
            float(block.ids[second]),
            float(block.slot),
            venue,
            same,
            wk,
            float(first not in block.fbs),
            float(second not in block.fbs),
        ]

    rows, targets = [], []
    for block in blocks:
        for game in block.games:
            conference = block.current.conference.get(game.home_team)
            same = float(
                conference is not None
                and conference == block.current.conference.get(game.away_team)
            )
            venue = 0.0 if game.neutral_site else 1.0
            margin = max(-CAP, min(CAP, float(game.home_margin)))
            for first, second, at_venue, target in (
                (game.home_team, game.away_team, venue, margin),
                (game.away_team, game.home_team, -venue, -margin),
            ):
                rows.append(
                    row(block, (first, second), at_venue, same, float(game.week))
                )
                targets.append(target)

    teams = sorted(blocks[-1].fbs)
    pairs = round_robin(teams, rounds=PURE_ROUNDS)
    ordered = [*pairs, *[(b, a) for a, b in pairs]]
    queries = [row(blocks[-1], (a, b), 0.0, 0.0, float(week + 1)) for a, b in ordered]
    return PureData(
        teams=teams,
        matrix=Matrix(
            rows=np.array(rows, float),
            targets=np.array(targets),
            queries=np.array(queries, float),
        ),
        pairs=ordered,
    )


def pure_ratings(
    seasons: dict[int, Season], season: int, week: int, tabpfn: TabPFN
) -> dict[str, float]:
    """TabPFN as the graph solver: ratings in points, at scale 1.

    Least squares on the predicted neutral margins gives one rating per
    team, and no scale from earlier seasons follows, because the context
    calibrates the shrinkage itself.
    That is the design as frozen, and also its most obvious open lever.
    """
    data = pure_data(seasons, season, week)
    digest = hashlib.sha256(
        json.dumps(
            [
                "regressor",
                [0, 1, 2],
                data.matrix.rows.tolist(),
                data.matrix.targets.tolist(),
                data.matrix.queries.tolist(),
            ]
        ).encode()
    ).hexdigest()[:16]
    values = tabpfn.predict(
        f"f1-past2-{season}-w{week}", digest, data.matrix, categorical=[0, 1, 2]
    )
    return least_squares_ratings(data.teams, data.pairs, values)


def id_ridge_ratings(
    seasons: dict[int, Season], season: int, week: int
) -> dict[str, float]:
    """Rate the pure control: plain ridge on the same current games and IDs.

    No transform, no FCS prior mean, no scale from earlier seasons, only
    capped margins with home field removed and one penalty for everyone.
    Whatever the pure arm gains over this, it learned in the context.
    """
    fbs, games = _season_games(seasons[season], week)
    teams = sorted({t for g in games for t in (g.home_team, g.away_team)})
    pairs = [(g.home_team, g.away_team) for g in games]
    margins = np.array(
        [
            max(-CAP, min(CAP, float(g.home_margin)))
            - (0.0 if g.neutral_site else HOME_FIELD)
            for g in games
        ]
    )
    ratings = least_squares_ratings(teams, pairs, margins, lam=1.0, center=False)
    mean = float(np.mean([ratings[t] for t in fbs]))
    return {t: ratings[t] - mean for t in fbs}


# --- the hybrid arm ---------------------------------------------------------


@dataclass(frozen=True)
class CutState:
    """The calibrated graph and its diagnostics at one cutoff."""

    graph: dict[str, float]
    features: dict[str, dict[str, float]]
    teams: list[str]
    conference: dict[str, str]


def ridge_fit_predict(matrix: Matrix, lam: float) -> np.ndarray:
    """Standardized ridge with an intercept, the hybrid's local control."""
    rows, queries = matrix.rows, matrix.queries
    center, spread = rows.mean(0), rows.std(0) + 1e-9
    design = np.column_stack([np.ones(len(rows)), (rows - center) / spread])
    query = np.column_stack([np.ones(len(queries)), (queries - center) / spread])
    penalty = lam * np.diag(np.r_[0.0, np.ones(design.shape[1] - 1)])
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ matrix.targets)
    return np.asarray(query @ weights, dtype=float)


def orthogonalize(
    correction: dict[str, float], graph: dict[str, float]
) -> dict[str, float]:
    """Remove the constant and graph-linear part of a correction.

    The graph scale is log-loss optimal on earlier seasons with a fixed
    sigma, which sits below the margin truth, so a margin-trained
    corrector always wants to re-expand the ratings.
    That expansion is calibration rather than ranking, and whether it
    helps depends on how predictable the evaluated season happens to be.
    Projecting it out keeps the hybrid honest about what it adds.
    """
    teams = sorted(graph)
    values = np.array([graph[t] for t in teams])
    design = np.column_stack([np.ones(len(values)), values])
    raw = np.array([correction[t] for t in teams])
    coef, *_ = np.linalg.lstsq(design, raw, rcond=None)
    rest = raw - design @ coef
    return {t: float(rest[i]) for i, t in enumerate(teams)}


class Hybrid:
    """The full graph plus a game-residual correction, one season at a time.

    Training rows are future games of week-8 and week-12 cutoffs in
    strictly earlier seasons.
    Each row carries the graph spread, its absolute value, differences of
    the two teams' cutoff diagnostics, a few shared levels, the
    same-conference flag, the home flag and the cutoff week, and the
    target is the margin minus the graph spread, capped at 45.
    Queries are neutral round-robin pairs at both cutoffs of the season
    being rated, so one fit serves them, aggregated into one correction
    per team by least squares.
    """

    def __init__(self, seasons: dict[int, Season], tabpfn: TabPFN) -> None:
        """Remember the data, and build the two calibrated methods it needs."""
        self.seasons = seasons
        self.tabpfn = tabpfn
        self._features: dict[tuple[int, int], dict[str, list[float]]] = {}
        self._states: dict[tuple[int, int], CutState] = {}
        self.graph_method = Method(seasons, lambda s, w: full_graph(seasons, s, w))
        self.supervised_method = Method(seasons, self._supervised_raw)

    def graph(self, season: int, week: int) -> dict[str, float]:
        """Return the baseline: the full graph, scale from earlier seasons."""
        return self.graph_method.ratings(season, week)

    def _raw_features(self, season: int, week: int) -> dict[str, list[float]]:
        if (season, week) not in self._features:
            self._features[season, week] = supervised_features(
                self.seasons[season], week
            )
        return self._features[season, week]

    def _supervised_raw(self, season: int, week: int) -> dict[str, float] | None:
        """Run the ranking-strategies supervised ridge, allowed from 2015.

        The original experiment refused seasons before 2016 for lack of
        history, but a correction trained from 2015 needs the diagnostic
        there too, so the same rows, targets and mean-team queries run one
        season earlier here.
        """
        if season <= FIRST_SEASON:
            return None
        rows, targets = [], []
        for past in range(FIRST_SEASON, season):
            for at in (week - 2, week, week + 2):
                features = self._raw_features(past, at)
                seen, later = split_at_week(self.seasons[past].fbs, at)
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
                        targets.append(max(-CAP, min(CAP, float(game.home_margin))))
        raw = np.array(rows)
        center, spread = raw.mean(0), raw.std(0) + 1e-9
        current = self._raw_features(season, week)
        teams = sorted(current)
        mean_team = np.mean([current[t] for t in teams], axis=0)
        queries = np.array(
            [[*(np.array(current[t]) - mean_team), 0.0, float(week)] for t in teams]
        )
        design = np.column_stack([np.ones(len(raw)), (raw - center) / spread])
        penalty = 10.0 * np.diag(np.r_[0.0, np.ones(design.shape[1] - 1)])
        weights = np.linalg.solve(
            design.T @ design + penalty, design.T @ np.array(targets)
        )
        values = (
            np.column_stack([np.ones(len(teams)), (queries - center) / spread])
            @ weights
        )
        return {t: float(v) for t, v in zip(teams, values, strict=True)}

    def _posterior_variances(self, season: int, week: int) -> dict[str, float]:
        """Diagonal of the inverse graph matrix, one variance per FBS team.

        The matrix depends only on who played whom and on the penalties,
        never on the margins, so rebuilding its structure is enough.
        """
        current = self.seasons[season]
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
        nodes = [*teams, *fcs_teams]
        lams = {**dict.fromkeys(teams, LAMBDA), **dict.fromkeys(fcs_teams, FCS_LAMBDA)}
        index = {t: i for i, t in enumerate(nodes)}
        matrix = np.diag([lams[t] for t in nodes])
        for game in [*seen, *crossover, *fcs_games]:
            cols = [index[game.home_team], index[game.away_team]]
            co = np.array([1.0, -1.0])
            matrix[np.ix_(cols, cols)] += np.outer(co, co)
        variances = np.diag(np.linalg.inv(matrix))
        return {t: float(variances[index[t]]) for t in teams}

    def state(self, season: int, week: int) -> CutState:
        """Graph, diagnostics and conference labels at one cutoff.

        Every diagnostic uses only games through the cut: how much the
        graph knows about a team, how its seen games ran against the
        graph, who it played, and where the supervised model disagrees.
        """
        if (season, week) in self._states:
            return self._states[season, week]
        graph = self.graph(season, week)
        supervised = self.supervised_method.ratings(season, week)
        scale = self.graph_method.scale(season, week)
        variances = self._posterior_variances(season, week)
        seen, _ = split_at_week(self.seasons[season].fbs, week)
        features = {}
        for team, schedule in games_by_team(seen).items():
            ordered = sorted(schedule, key=lambda g: (g.week, g.start_date))
            residuals, opponents, expected, wins = [], [], 0.0, 0.0
            for game in ordered:
                opponent = game.opponent_of(team)
                home = (
                    0.0
                    if game.neutral_site
                    else (HOME_FIELD if game.home_team == team else -HOME_FIELD)
                )
                spread = graph[team] - graph[opponent] + home
                residuals.append(game.margin_for(team) - spread)
                opponents.append(graph[opponent])
                expected += win_probability(spread)
                wins += float(game.margin_for(team) > 0)
            features[team] = {
                "graph": graph[team],
                "games": float(len(ordered)),
                "post_sd": math.sqrt(variances[team]) * scale,
                "resid_mean": float(np.mean(residuals)),
                "resid_recent": float(np.mean(residuals[-3:])),
                "resid_sd": float(np.std(residuals)),
                "wins_minus_exp": wins - expected,
                "opp_mean": float(np.mean(opponents)),
                "pace": float(
                    np.mean([g.home_points + g.away_points for g in ordered])
                ),
                "close_share": float(
                    np.mean([abs(g.margin_for(team)) <= CLOSE for g in ordered])
                ),
                "home_share": float(
                    np.mean(
                        [
                            0.0
                            if g.neutral_site
                            else (1.0 if g.home_team == team else -1.0)
                            for g in ordered
                        ]
                    )
                ),
                "sup_diff": supervised.get(team, graph[team]) - graph[team],
            }
        state = CutState(
            graph=graph,
            features=features,
            teams=sorted(graph),
            conference=dict(self.seasons[season].conference),
        )
        self._states[season, week] = state
        return state

    @staticmethod
    def _game_row(
        state: CutState, home: str, away: str, week: int, home_flag: float
    ) -> list[float]:
        """One matchup as the corrector sees it, in the frozen column order."""
        f = state.features
        spread = f[home]["graph"] - f[away]["graph"]
        conference = state.conference.get(home)
        return [
            spread,
            abs(spread),
            *[f[home][name] - f[away][name] for name in DIAGNOSTICS],
            (f[home]["graph"] + f[away]["graph"]) / 2,
            (f[home]["pace"] + f[away]["pace"]) / 2,
            min(f[home]["games"], f[away]["games"]),
            float(conference is not None and conference == state.conference.get(away)),
            float(home_flag),
            float(week),
        ]

    def _matrix(
        self, season: int
    ) -> tuple[
        Matrix, list[tuple[tuple[int, int], list[str], list[tuple[str, str]], int]]
    ]:
        """Training rows from earlier seasons, queries for both cuts."""
        rows, targets = [], []
        for past in range(FIRST_TRAINING, season):
            for week in CUTS:
                state = self.state(past, week)
                for game in scored_games(self.seasons, past, week):
                    home = 0.0 if game.neutral_site else HOME_FIELD
                    spread = (
                        state.graph[game.home_team] - state.graph[game.away_team] + home
                    )
                    rows.append(
                        self._game_row(
                            state,
                            game.home_team,
                            game.away_team,
                            week,
                            0 if game.neutral_site else 1,
                        )
                    )
                    targets.append(max(-CAP, min(CAP, game.home_margin - spread)))
        queries = []
        spans: list[tuple[tuple[int, int], list[str], list[tuple[str, str]], int]] = []
        for week in CUTS:
            state = self.state(season, week)
            pairs = round_robin(state.teams, rounds=HYBRID_ROUNDS)
            spans.append(((season, week), state.teams, pairs, len(queries)))
            queries.extend(
                self._game_row(state, home, away, week, 0) for home, away in pairs
            )
        matrix = Matrix(
            rows=np.array(rows, float),
            targets=np.array(targets, float),
            queries=np.array(queries, float),
        )
        return matrix, spans

    def corrections(
        self, season: int, estimator: str = "tabpfn"
    ) -> dict[tuple[int, int], dict[str, float]]:
        """Raw correction per team for both cuts, before orthogonalizing.

        ``ridge`` sees the identical rows, targets and queries, so any
        difference between the two estimators is the estimator and nothing
        else.
        """
        matrix, spans = self._matrix(season)
        if estimator == "ridge":
            values = ridge_fit_predict(matrix, lam=RIDGE_LAMBDA)
        elif estimator == "tabpfn":
            digest = hashlib.sha256(
                json.dumps(
                    [
                        matrix.rows.tolist(),
                        matrix.targets.tolist(),
                        matrix.queries.tolist(),
                        None,
                        None,
                    ]
                ).encode()
            ).hexdigest()[:16]
            values = self.tabpfn.predict(f"tabpfn-game-v2-{season}", digest, matrix)
        else:
            msg = f"unknown estimator {estimator!r}"
            raise ValueError(msg)
        return {
            cut: least_squares_ratings(
                teams, pairs, values[start : start + len(pairs)], lam=0.1, center=False
            )
            for cut, teams, pairs, start in spans
        }
