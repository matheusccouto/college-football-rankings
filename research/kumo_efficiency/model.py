"""Raw team state at a cutoff, and the one table Kumo or ridge learns from.

A team state holds only facts from games through the cutoff: scores, raw
ESPN box scores, play-by-play quantities computed from raw plays in
``pbp.py``, games against FCS teams kept apart, and the raw context of
opponents in their other games, plus one more hop for margin and yards
per play. No rating, schedule adjustment, betting line, ready-made EPA
or team identity appears anywhere. Deciding what a result against a
given schedule is worth stays the model's job, because the graph that
does that adjustment by hand is the opponent in this experiment.

Training rows are real FBS games played after historical cutoffs in
strictly earlier seasons, which is the frozen-ranking task itself rather
than next-game prediction. The query asks about neutral-field pairs at
the current cut, and least squares over the predicted margins closes the
ratings, so one table and one model call produce a ranking.
"""

import csv
import gzip
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from college_football_rankings.rankings import (
    HOME_FIELD,
    Game,
    games_by_team,
    split_at_week,
)
from research.probit import Observation, fit
from research.ranking_strategies.model import Season, load_season
from research.tabpfn.model import round_robin
from research.tabpfn_graph.model import least_squares_ratings

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

CAP = 45.0
CLOSE = 7.0
ROUNDS = 24
FIRST_SCHEDULE = 2005  # the program-prior arm needs the season before 2006
LAST_SEASON = 2023  # 2024/25 stay untouched in this round
RECENT = 3

# What a rate says when no game behind it has the stat. These are rough
# league-typical values, and the coverage features beside them tell the
# model how much evidence a state actually carries.
NEUTRAL = {
    "ypp": 5.6,
    "pass_ypp": 6.8,
    "rush_ypp": 4.3,
    "third": 0.40,
    "fourth": 0.50,
    "completion": 0.60,
    "success": 0.42,
    "explosive": 0.10,
    "sack": 0.06,
    "stuff": 0.18,
    "pbp_ypp": 5.6,
}

SCORE = ("games", "win_pct", "margin", "points_for", "points_against")
SCORE_EXTRA = ("margin_sd", "close_share", "home_share", "total_points")
BOX = (
    "ypp_for",
    "ypp_against",
    "pass_ypp_for",
    "pass_ypp_against",
    "rush_ypp_for",
    "rush_ypp_against",
    "plays_for",
    "plays_against",
    "third_for",
    "third_against",
    "turnovers_for",
    "turnovers_against",
)
BOX_EXTRA = (
    "first_downs_for",
    "first_downs_against",
    "completion_for",
    "completion_against",
    "pass_share",
    "ints_for",
    "ints_against",
    "fumbles_for",
    "fumbles_against",
    "fourth_for",
    "penalty_yards",
    "yards_for",
    "yards_against",
    "box_share",
)
PBP = (
    "success_for",
    "success_against",
    "explosive_for",
    "explosive_against",
    "pbp_ypp_for",
    "pbp_ypp_against",
    "sack_for",
    "sack_against",
)
PBP_EXTRA = (
    "rush_success_for",
    "rush_success_against",
    "pass_success_for",
    "pass_success_against",
    "tfl_for",
    "tfl_against",
    "stuff_for",
    "stuff_against",
    "drives_for",
    "start_yards_for",
    "start_yards_against",
    "points_per_drive_for",
    "points_per_drive_against",
    "redzone_for",
    "redzone_against",
    "pbp_share",
)
CONTEXT = (
    "win_pct",
    "margin",
    "points_for",
    "points_against",
    "ypp_for",
    "ypp_against",
    "pass_ypp_for",
    "pass_ypp_against",
    "rush_ypp_for",
    "rush_ypp_against",
    "third_for",
    "third_against",
    "turnovers_for",
    "turnovers_against",
)
PBP_CONTEXT = ("success_for", "success_against", "explosive_for", "explosive_against")
HOP2 = ("margin", "win_pct", "ypp_for", "ypp_against")
FCS = ("fcs_games", "fcs_margin")
FCS_EXTRA = ("fcs_ypp_for", "fcs_ypp_against", "fcs_opp_margin")
FORM = ("recent_margin", "recent_ypp_for", "recent_ypp_against", "recent_win_pct")


def _capped(value: float, cap: float = CAP) -> float:
    return max(-cap, min(cap, value))


def _ratio(num: float, den: float, fallback: float = 0.0) -> float:
    return num / den if den else fallback


def _pair(text: str, sep: str) -> tuple[float, float]:
    first, _, second = text.partition(sep)
    return float(first or 0), float(second or 0)


def _box_row(row: dict[str, str]) -> dict[str, float] | None:
    """One team's raw box line, or ``None`` when ESPN published nothing."""
    if not row["totalYards"]:
        return None
    third_made, third_att = _pair(row["thirdDownEff"], "-")
    fourth_made, fourth_att = _pair(row["fourthDownEff"], "-")
    completions, pass_att = _pair(row["completionAttempts"], "/")
    _, penalty_yards = _pair(row["totalPenaltiesYards"], "-")
    return {
        "first_downs": float(row["firstDowns"] or 0),
        "third_made": third_made,
        "third_att": third_att,
        "fourth_made": fourth_made,
        "fourth_att": fourth_att,
        "yards": float(row["totalYards"]),
        "pass_yards": float(row["netPassingYards"] or 0),
        "completions": completions,
        "pass_att": pass_att,
        "rush_yards": float(row["rushingYards"] or 0),
        "rush_att": float(row["rushingAttempts"] or 0),
        "penalty_yards": penalty_yards,
        "turnovers": float(row["turnovers"] or 0),
        "fumbles": float(row["fumblesLost"] or 0),
        "ints": float(row["interceptions"] or 0),
    }


def load_box(data_dir: Path, season: int) -> dict[str, dict[str, dict[str, float]]]:
    """Box lines by game and side; team names come from the schedule."""
    path = data_dir / "box" / f"team_box_{season}.csv.gz"
    result: dict[str, dict[str, dict[str, float]]] = {}
    if not path.exists():
        msg = (
            f"{path} is missing; download it from the espn_cfb_team_box "
            "release of sportsdataverse/sportsdataverse-data (see the README)"
        )
        raise FileNotFoundError(msg)
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            line = _box_row(row)
            if line is not None:
                result.setdefault(row["game_id"], {})[row["home_away"]] = line
    return result


def load_pbp(data_dir: Path, season: int) -> dict[str, dict[str, dict[str, float]]]:
    """Play-by-play sums by game and side, from the aggregate ``pbp.py`` wrote."""
    path = data_dir / "pbp" / f"team_game_{season}.csv"
    result: dict[str, dict[str, dict[str, float]]] = {}
    if not path.exists():
        msg = (
            f"{path} is missing; download play_by_play_{season}.parquet "
            "from the espn_cfb_pbp release of "
            "sportsdataverse/sportsdataverse-data, then run pbp.py "
            "(see the README)"
        )
        raise FileNotFoundError(msg)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            game_id, side = row.pop("game_id"), row.pop("home_away")
            # The box score also has ints and fumbles, and the two sources
            # merge into one set of sums. Unprefixed, whichever merged last
            # silently won.
            result.setdefault(game_id, {})[side] = {
                f"pbp_{key}" if key in ("ints", "fumbles") else key: float(value)
                for key, value in row.items()
            }
    return result


def _contribution(
    game: Game,
    team: str,
    box: dict[str, dict[str, dict[str, float]]],
    pbp: dict[str, dict[str, dict[str, float]]],
) -> dict[str, float]:
    """Return what one game adds to a team's sums, offense and defense together."""
    margin = float(game.margin_for(team))
    home = team == game.home_team
    sums = {
        "games": 1.0,
        "wins": float(margin > 0),
        "margin": _capped(margin),
        "margin_sq": _capped(margin) ** 2,
        "margin21": _capped(margin, 21.0),
        "close": float(abs(margin) <= CLOSE),
        "home": float(home and not game.neutral_site),
        "points_for": float(game.home_points if home else game.away_points),
        "points_against": float(game.away_points if home else game.home_points),
    }
    for source, tag in ((box, "box"), (pbp, "pbp")):
        sides = source.get(game.game_id, {})
        own = sides.get("home" if home else "away")
        other = sides.get("away" if home else "home")
        if own is None or other is None:
            continue
        sums[f"{tag}_games"] = 1.0
        sums.update({f"{key}_for": value for key, value in own.items()})
        sums.update({f"{key}_against": value for key, value in other.items()})
    return sums


def _add(total: dict[str, float], part: dict[str, float], sign: float = 1.0) -> None:
    for key, value in part.items():
        total[key] = total.get(key, 0.0) + sign * value


def derived(sums: dict[str, float]) -> dict[str, float]:
    """Turn sums into the explainable features a state carries.

    Rates divide summed numerators by summed denominators, so a team that
    ran ninety plays once does not count the same as one that ran fifty.
    Yards per play prefers total yards, because pass and rush components
    disagree with the total before 2012.
    """
    get = sums.get
    games = get("games", 0.0)
    box_games, pbp_games = get("box_games", 0.0), get("pbp_games", 0.0)
    result = {
        "games": games,
        "win_pct": _ratio(get("wins", 0.0), games, 0.5),
        "margin": _ratio(get("margin", 0.0), games),
        "margin21": _ratio(get("margin21", 0.0), games),
        "points_for": _ratio(get("points_for", 0.0), games, 28.0),
        "points_against": _ratio(get("points_against", 0.0), games, 28.0),
        "close_share": _ratio(get("close", 0.0), games, 0.3),
        "home_share": _ratio(get("home", 0.0), games, 0.5),
        "box_share": _ratio(box_games, games),
        "pbp_share": _ratio(pbp_games, games),
    }
    result["total_points"] = result["points_for"] + result["points_against"]
    variance = _ratio(get("margin_sq", 0.0), games) - result["margin"] ** 2
    result["margin_sd"] = math.sqrt(max(variance, 0.0))
    for side in ("for", "against"):
        plays = get(f"pass_att_{side}", 0.0) + get(f"rush_att_{side}", 0.0)
        scrimmage = get(f"plays_{side}", 0.0)
        result |= {
            f"ypp_{side}": _ratio(get(f"yards_{side}", 0.0), plays, NEUTRAL["ypp"]),
            f"pass_ypp_{side}": _ratio(
                get(f"pass_yards_{side}", 0.0),
                get(f"pass_att_{side}", 0.0),
                NEUTRAL["pass_ypp"],
            ),
            f"rush_ypp_{side}": _ratio(
                get(f"rush_yards_{side}", 0.0),
                get(f"rush_att_{side}", 0.0),
                NEUTRAL["rush_ypp"],
            ),
            f"plays_{side}": _ratio(plays, box_games, 68.0),
            f"yards_{side}": _ratio(get(f"yards_{side}", 0.0), box_games, 380.0),
            f"first_downs_{side}": _ratio(
                get(f"first_downs_{side}", 0.0), box_games, 20.0
            ),
            f"third_{side}": _ratio(
                get(f"third_made_{side}", 0.0),
                get(f"third_att_{side}", 0.0),
                NEUTRAL["third"],
            ),
            f"fourth_{side}": _ratio(
                get(f"fourth_made_{side}", 0.0),
                get(f"fourth_att_{side}", 0.0),
                NEUTRAL["fourth"],
            ),
            f"completion_{side}": _ratio(
                get(f"completions_{side}", 0.0),
                get(f"pass_att_{side}", 0.0),
                NEUTRAL["completion"],
            ),
            f"turnovers_{side}": _ratio(get(f"turnovers_{side}", 0.0), box_games, 1.6),
            f"ints_{side}": _ratio(get(f"ints_{side}", 0.0), box_games, 0.9),
            f"fumbles_{side}": _ratio(get(f"fumbles_{side}", 0.0), box_games, 0.7),
            f"success_{side}": _ratio(
                get(f"successes_{side}", 0.0), scrimmage, NEUTRAL["success"]
            ),
            f"explosive_{side}": _ratio(
                get(f"explosives_{side}", 0.0), scrimmage, NEUTRAL["explosive"]
            ),
            f"sack_{side}": _ratio(
                get(f"sacks_{side}", 0.0),
                get(f"dropbacks_{side}", 0.0),
                NEUTRAL["sack"],
            ),
            f"stuff_{side}": _ratio(
                get(f"stuffs_{side}", 0.0), get(f"rushes_{side}", 0.0), NEUTRAL["stuff"]
            ),
            f"pbp_ypp_{side}": _ratio(
                get(f"play_yards_{side}", 0.0), scrimmage, NEUTRAL["pbp_ypp"]
            ),
            f"drives_{side}": _ratio(get(f"drives_{side}", 0.0), pbp_games, 12.0),
            f"start_yards_{side}": _ratio(
                get(f"start_yards_{side}", 0.0), get(f"drives_{side}", 0.0), 70.0
            ),
            f"points_per_drive_{side}": _ratio(
                get(f"drive_points_{side}", 0.0), get(f"drives_{side}", 0.0), 2.2
            ),
            f"redzone_{side}": _ratio(
                get(f"redzone_points_{side}", 0.0),
                get(f"redzone_trips_{side}", 0.0),
                4.5,
            ),
            f"rush_success_{side}": _ratio(
                get(f"rush_successes_{side}", 0.0),
                get(f"rushes_{side}", 0.0),
                NEUTRAL["success"],
            ),
            f"pass_success_{side}": _ratio(
                get(f"pass_successes_{side}", 0.0),
                get(f"dropbacks_{side}", 0.0),
                NEUTRAL["success"],
            ),
            f"tfl_{side}": _ratio(get(f"tfls_{side}", 0.0), scrimmage, 0.08),
            f"all_success_{side}": _ratio(
                get(f"all_successes_{side}", 0.0),
                get(f"all_plays_{side}", 0.0),
                NEUTRAL["success"],
            ),
            f"all_ypp_{side}": _ratio(
                get(f"all_yards_{side}", 0.0),
                get(f"all_plays_{side}", 0.0),
                NEUTRAL["pbp_ypp"],
            ),
            f"redzone_trips_{side}": _ratio(
                get(f"redzone_trips_{side}", 0.0), pbp_games, 3.5
            ),
        }
    attempts = get("pass_att_for", 0.0) + get("rush_att_for", 0.0)
    result["pass_share"] = _ratio(get("pass_att_for", 0.0), attempts, 0.45)
    result["penalty_yards"] = _ratio(get("penalty_yards_for", 0.0), box_games, 55.0)
    return result


def _context(
    by_team: dict[str, list[Game]],
    without: Callable[[str, Game], dict[str, float]],
    team: str,
    schedule: list[Game],
) -> dict[str, float]:
    """Opponent context three hops out, direct games excluded at each hop."""
    contexts, hops, thirds = [], [], []
    for game in schedule:
        opponent = game.opponent_of(team)
        others = [g for g in by_team[opponent] if g.game_id != game.game_id]
        if others:
            contexts.append(without(opponent, game))
        for second in others:
            far = second.opponent_of(opponent)
            rest = [g for g in by_team[far] if g.game_id != second.game_id]
            if rest:
                hops.append(without(far, second))
            thirds.extend(
                without(third.opponent_of(far), third)
                for third in rest
                if len(by_team[third.opponent_of(far)]) > 1
            )
    result: dict[str, float] = {}
    for prefix, group in (("opp", contexts), ("hop2", hops), ("hop3", thirds)):
        keys = group[0] if group else derived({})
        result.update(
            {
                f"{prefix}_{key}": (
                    sum(item[key] for item in group) / len(group)
                    if group
                    else derived({})[key]
                )
                for key in keys
            }
        )
    return result


@dataclass
class Data:
    """Schedules, box scores and play aggregates, with states cached per cut."""

    data_dir: Path
    seasons: dict[int, Season] = field(default_factory=dict)
    box_cache: dict[int, dict[str, dict[str, dict[str, float]]]] = field(
        default_factory=dict
    )
    pbp_cache: dict[int, dict[str, dict[str, dict[str, float]]]] = field(
        default_factory=dict
    )
    _states: dict[tuple[int, int], dict[str, dict[str, float]]] = field(
        default_factory=dict
    )

    def load(self, last: int = LAST_SEASON) -> Data:
        """Load schedules through ``last``; 2024/25 are refused, not skipped."""
        if last > LAST_SEASON:
            msg = f"this round does not touch seasons past {LAST_SEASON}"
            raise ValueError(msg)
        self.seasons = {
            s: load_season(self.data_dir, s) for s in range(FIRST_SCHEDULE, last + 1)
        }
        return self

    def box(self, season: int) -> dict[str, dict[str, dict[str, float]]]:
        """Box lines for one season, loaded once."""
        if season not in self.box_cache:
            self.box_cache[season] = load_box(self.data_dir, season)
        return self.box_cache[season]

    def pbp(self, season: int) -> dict[str, dict[str, dict[str, float]]]:
        """Play aggregates for one season, loaded once."""
        if season not in self.pbp_cache:
            self.pbp_cache[season] = load_pbp(self.data_dir, season)
        return self.pbp_cache[season]

    def states(self, season: int, week: int) -> dict[str, dict[str, float]]:
        """Every FBS team's raw state after ``week`` of ``season``.

        Opponent context excludes the direct game, because a team's own
        result leaking back through its schedule would teach the model a
        mechanical correlation instead of schedule strength. The second
        hop averages the opponents of opponents the same way.
        """
        if (season, week) in self._states:
            return self._states[season, week]
        current = self.seasons[season]
        seen, _ = split_at_week(current.fbs, week)
        by_team = games_by_team(seen)
        box, pbp = self.box(season), self.pbp(season)
        parts = {
            (game.game_id, team): _contribution(game, team, box, pbp)
            for game in seen
            for team in (game.home_team, game.away_team)
        }
        totals: dict[str, dict[str, float]] = {}
        for team, schedule in by_team.items():
            sums: dict[str, float] = {}
            for game in schedule:
                _add(sums, parts[game.game_id, team])
            totals[team] = sums

        memo: dict[tuple[str, str], dict[str, float]] = {}

        def without(team: str, game: Game) -> dict[str, float]:
            key = (team, game.game_id)
            if key not in memo:
                sums = dict(totals[team])
                _add(sums, parts[game.game_id, team], sign=-1.0)
                memo[key] = derived(sums)
            return memo[key]

        fcs = self._fcs(season, week, set(by_team))
        result = {}
        for team, schedule in by_team.items():
            state = derived(totals[team])
            state.update(_context(by_team, without, team, schedule))
            recent: dict[str, float] = {}
            for game in schedule[-RECENT:]:
                _add(recent, parts[game.game_id, team])
            form = derived(recent)
            state.update(
                {
                    "recent_margin": form["margin"],
                    "recent_ypp_for": form["ypp_for"],
                    "recent_ypp_against": form["ypp_against"],
                    "recent_win_pct": form["win_pct"],
                }
            )
            state.update(fcs[team])
            result[team] = state
        self._states[season, week] = result
        return result

    def _fcs(
        self, season: int, week: int, teams: set[str]
    ) -> dict[str, dict[str, float]]:
        """Games against FCS teams, kept apart, with the opponents' raw margin."""
        current = self.seasons[season]
        box = self.box(season)

        def through(games: list[Game]) -> list[Game]:
            return [g for g in games if g.season_type == "regular" and g.week <= week]

        fcs_margins: dict[str, list[float]] = {}
        for game in through(current.fcs):
            for team in (game.home_team, game.away_team):
                fcs_margins.setdefault(team, []).append(
                    _capped(float(game.margin_for(team)))
                )
        own: dict[str, list[tuple[Game, str]]] = {team: [] for team in teams}
        for game in through(current.crossover):
            for team in (game.home_team, game.away_team):
                if team in teams:
                    own[team].append((game, game.opponent_of(team)))
        result = {}
        for team, games in own.items():
            sums: dict[str, float] = {}
            for game, _ in games:
                _add(sums, _contribution(game, team, box, {}))
            features = derived(sums)
            quality = [
                sum(fcs_margins[opp]) / len(fcs_margins[opp])
                for _, opp in games
                if fcs_margins.get(opp) is not None
            ]
            result[team] = {
                "fcs_games": float(len(games)),
                "fcs_margin": features["margin"] if games else 25.0,
                "fcs_ypp_for": features["ypp_for"] if games else 6.5,
                "fcs_ypp_against": features["ypp_against"] if games else 4.5,
                "fcs_opp_margin": sum(quality) / len(quality) if quality else 0.0,
            }
        return result


@dataclass(frozen=True)
class Design:
    """One declared variant: which features, which rows, which target."""

    name: str
    features: tuple[str, ...]
    first_training: int = 2006
    window: int | None = None  # last N training seasons, None keeps all
    cuts_from: int | None = 4  # historical cuts every two weeks from here
    include_next: bool = False  # also the cut two weeks past the target
    representation: str = "diff"  # or "both"
    target: str = "margin"  # or "win"
    swap: bool = False  # add every training row again, sides exchanged
    rounds: int = ROUNDS
    step: int = 2  # weeks between historical cuts
    cap: float = CAP  # margin cap on the target
    regular_only: bool = False  # train on regular-season targets alone
    max_rows: int | None = None  # evenly spaced context cap, ridge included
    cuts_back: int | None = None  # only cuts this many weeks before the target

    def training_weeks(self, week: int) -> tuple[int, ...]:
        """Historical cutoff weeks that train a cut at ``week``.

        Cuts much earlier than week 4 have one or two games per team and
        polluted every design that tried them, while cuts past the target
        teach from states with more evidence than the query carries.
        """
        first = self.cuts_from if self.cuts_from is not None else week
        if self.cuts_back is not None:
            first = max(first, week - self.cuts_back)
        last = week + 2 if self.include_next else week
        return tuple(range(first, last + 1, self.step))

    def columns(self) -> list[str]:
        """Column names in table order, so Kumo sees meaningful headers."""
        if self.representation == "both":
            return (
                [f"first_{name}" for name in self.features]
                + [f"second_{name}" for name in self.features]
                + ["cut_week"]
            )
        return [f"d_{name}" for name in self.features] + [
            "cut_week",
            "min_games",
            "mean_plays",
        ]

    def row(
        self, first: dict[str, float], second: dict[str, float], week: int
    ) -> list[float]:
        """One table row from two states."""
        if self.representation == "both":
            return (
                [first[name] for name in self.features]
                + [second[name] for name in self.features]
                + [float(week)]
            )
        return [first[name] - second[name] for name in self.features] + [
            float(week),
            min(first["games"], second["games"]),
            (first["plays_for"] + second["plays_for"]) / 2,
        ]


@dataclass(frozen=True)
class Table:
    """Training rows, targets and neutral queries for one cut."""

    rows: np.ndarray
    targets: np.ndarray
    queries: np.ndarray
    teams: list[str]
    pairs: list[tuple[str, str]]
    origins: list[tuple[int, int, str, str]]  # season, cut week, home, away per row


def table(data: Data, design: Design, season: int, week: int) -> Table:
    """Build the table for one cut from strictly earlier seasons.

    The target is the home margin capped at 45 with the shared home field
    removed, so queries need no venue column and a predicted value is
    already a neutral spread. Queries are shuffled round-robin pairs in
    both directions, which gives every team the same amount of work.
    """
    rows: list[list[float]] = []
    targets: list[float] = []
    origins: list[tuple[int, int, str, str]] = []
    first_season = design.first_training
    if design.window is not None:
        first_season = max(first_season, season - design.window)
    for past in range(first_season, season):
        for at in design.training_weeks(week):
            states = data.states(past, at)
            seen, later = split_at_week(data.seasons[past].fbs, at)
            known = set(games_by_team(seen))
            for game in later:
                if (
                    not {game.home_team, game.away_team} <= known
                    or not game.home_margin
                    or (design.regular_only and game.season_type != "regular")
                ):
                    continue
                home, away = states[game.home_team], states[game.away_team]
                if design.target == "win":
                    value = float(game.home_margin > 0)
                else:
                    value = _capped(float(game.home_margin), design.cap) - (
                        0.0 if game.neutral_site else HOME_FIELD
                    )
                rows.append(design.row(home, away, at))
                targets.append(value)
                origins.append((past, at, game.home_team, game.away_team))
                if design.swap:
                    rows.append(design.row(away, home, at))
                    targets.append(1.0 - value if design.target == "win" else -value)
                    origins.append((past, at, game.away_team, game.home_team))
    if design.max_rows is not None and len(rows) > design.max_rows:
        keep = np.linspace(0, len(rows) - 1, design.max_rows).astype(int)
        rows = [rows[i] for i in keep]
        targets = [targets[i] for i in keep]
        origins = [origins[i] for i in keep]
    current = data.states(season, week)
    teams = sorted(current)
    pairs = round_robin(teams, design.rounds)
    ordered = [*pairs, *[(b, a) for a, b in pairs]]
    return Table(
        rows=np.array(rows),
        targets=np.array(targets),
        queries=np.array(
            [design.row(current[a], current[b], week) for a, b in ordered]
        ),
        teams=teams,
        pairs=ordered,
        origins=origins,
    )


def ridge_predict(table_: Table, lam: float = 30.0) -> np.ndarray:
    """Ridge regression on standardized rows, the cheap local control."""
    center, spread = table_.rows.mean(0), table_.rows.std(0) + 1e-9
    design = np.column_stack(
        [np.ones(len(table_.rows)), (table_.rows - center) / spread]
    )
    penalty = lam * np.diag(np.r_[0.0, np.ones(design.shape[1] - 1)])
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ table_.targets)
    queries = np.column_stack(
        [np.ones(len(table_.queries)), (table_.queries - center) / spread]
    )
    return np.asarray(queries @ weights, dtype=float)


def logistic_predict(table_: Table, lam: float = 30.0) -> np.ndarray:
    """Ridge logistic regression, the control for the win target."""
    center, spread = table_.rows.mean(0), table_.rows.std(0) + 1e-9
    design = np.column_stack(
        [np.ones(len(table_.rows)), (table_.rows - center) / spread]
    )
    weights = np.zeros(design.shape[1])
    penalty = lam * np.r_[0.0, np.ones(design.shape[1] - 1)]
    for _ in range(50):
        p = 1 / (1 + np.exp(-design @ weights))
        gradient = design.T @ (p - table_.targets) + penalty * weights
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + np.diag(penalty)
        weights -= np.linalg.solve(hessian, gradient)
    queries = np.column_stack(
        [np.ones(len(table_.queries)), (table_.queries - center) / spread]
    )
    return np.asarray(1 / (1 + np.exp(-queries @ weights)), dtype=float)


def ratings_from_margins(table_: Table, margins: np.ndarray) -> dict[str, float]:
    """Close ratings from predicted neutral margins by least squares."""
    return least_squares_ratings(table_.teams, table_.pairs, margins)


def ratings_from_probabilities(
    table_: Table, probabilities: np.ndarray
) -> dict[str, float]:
    """Close ratings from neutral win probabilities through the shared probit."""
    observations = [
        Observation(a, b, float(p))
        for (a, b), p in zip(table_.pairs, probabilities, strict=True)
    ]
    return fit(table_.teams, observations).ratings
