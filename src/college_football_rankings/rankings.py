"""Games and the ranking: one ridge regression over FBS and FCS results.

The product shows a ranking, so it carries no probability machinery at
all: no scale fitted on earlier seasons, no sigma, no win probability.
A scale cannot change an order, and the page never promised one. Scoring
and the 2020 iterative algorithm the graph replaced live in
``research/``, where they are still the yardstick and the history.
"""

import argparse
import csv
import gzip
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import httpx
import numpy as np

HOME_FIELD = 2.5
# Blowouts stop counting here. Without a cap, running up the score on a
# weak FCS team buys rating the rest of the schedule never confirms.
CAP = 45.0
# Where an FCS team starts, in points below an average FBS team. Its own
# games move it from there, which is the point of giving it a node.
FCS_START = -26.0
# SportsDataverse season types, as the poll file spells them.
REGULAR = 2
POSTSEASON = 3


@dataclass(frozen=True)
class Game:
    """One completed game. Divisions default to FBS for synthetic games."""

    game_id: str
    season: int
    week: int
    season_type: str
    start_date: str
    neutral_site: bool
    home_team: str
    away_team: str
    home_points: int
    away_points: int
    home_division: str = "fbs"
    away_division: str = "fbs"
    home_id: str = ""
    away_id: str = ""

    @property
    def home_margin(self) -> int:
        """Home points minus away points."""
        return self.home_points - self.away_points

    def margin_for(self, team: str) -> int:
        """Margin from ``team``'s point of view."""
        return self.home_margin if team == self.home_team else -self.home_margin

    def opponent_of(self, team: str) -> str:
        """Return the other team."""
        return self.away_team if team == self.home_team else self.home_team

    def venue_for(self, team: str) -> str:
        """``H``, ``A`` or ``N`` from ``team``'s point of view."""
        if self.neutral_site:
            return "N"
        return "H" if team == self.home_team else "A"

    @property
    def week_label(self) -> str:
        """``W3`` in the regular season, ``P1`` in the postseason."""
        return f"{'P' if self.season_type == 'postseason' else 'W'}{self.week}"


def _game(row: dict[str, object], *, include_fcs: bool) -> Game | None:
    """Build a game from normalized keys, or skip rows we do not rank from."""
    divisions = tuple(
        str(row.get(f"{side}classification", row.get(f"{side}division"))).lower()
        for side in ("home", "away")
    )
    if str(row.get("completed")).lower() != "true":
        return None
    if not set(divisions) <= ({"fbs", "fcs"} if include_fcs else {"fbs"}):
        return None
    if row.get("homepoints") in (None, "") or row.get("awaypoints") in (None, ""):
        return None
    return Game(
        game_id=str(row.get("id", row.get("gameid"))),
        season=int(float(str(row["season"]))),
        week=int(float(str(row["week"]))),
        season_type=str(row["seasontype"]),
        start_date=str(row["startdate"]),
        neutral_site=str(row.get("neutralsite")).lower() == "true",
        home_team=str(row["hometeam"]),
        away_team=str(row["awayteam"]),
        home_points=int(float(str(row["homepoints"]))),
        away_points=int(float(str(row["awaypoints"]))),
        home_division=divisions[0],
        away_division=divisions[1],
        home_id=str(row.get("homeid", "")),
        away_id=str(row.get("awayid", "")),
    )


def _normalized(
    rows: list[dict[str, object]], *, include_fcs: bool = False
) -> list[Game]:
    games = {
        game.game_id: game
        for row in rows
        if (
            game := _game(
                {k.lower().replace("_", ""): v for k, v in row.items()},
                include_fcs=include_fcs,
            )
        )
    }
    return sorted(games.values(), key=lambda game: (game.start_date, game.game_id))


def load_csv(path: Path, *, include_fcs: bool = False) -> list[Game]:
    """Load completed games from a SportsDataverse schedules CSV.

    FBS against FBS by default, because the frozen experiments in
    ``research/`` were scored that way and their numbers should not move
    under them. The product asks for FCS games too.
    """
    if path.suffix == ".gz":
        with gzip.open(path, "rt", newline="") as handle:
            return _normalized(list(csv.DictReader(handle)), include_fcs=include_fcs)
    with path.open(newline="") as handle:
        return _normalized(list(csv.DictReader(handle)), include_fcs=include_fcs)


def fetch_cfbd(season: int, *, include_fcs: bool = False) -> list[Game]:
    """Fetch one season from CFBD, using ``CFBD_KEY``.

    Untested against the live API, since nobody here has a key yet. A game
    between divisions can arrive from both division queries, so the
    normalizer keeps one copy per game id.
    """
    key = os.environ.get("CFBD_KEY", "")
    if not key:
        msg = "CFBD_KEY is not set; get a free key at collegefootballdata.com/key"
        raise RuntimeError(msg)
    rows: list[dict[str, object]] = []
    with httpx.Client(
        base_url="https://api.collegefootballdata.com",
        headers={"Authorization": f"Bearer {key}"},
        timeout=60.0,
    ) as client:
        for division in ("fbs", "fcs") if include_fcs else ("fbs",):
            for season_type in ("regular", "postseason"):
                response = client.get(
                    "/games",
                    params={
                        "year": season,
                        "seasonType": season_type,
                        "division": division,
                    },
                )
                response.raise_for_status()
                rows.extend(response.json())
    return _normalized(rows, include_fcs=include_fcs)


def games_by_team(games: list[Game]) -> dict[str, list[Game]]:
    """Each team's games, teams sorted by name."""
    by_team: dict[str, list[Game]] = {}
    for game in games:
        by_team.setdefault(game.home_team, []).append(game)
        by_team.setdefault(game.away_team, []).append(game)
    return dict(sorted(by_team.items()))


def teams_in(games: list[Game]) -> list[str]:
    """Sorted team names."""
    return list(games_by_team(games))


def records(games: list[Game]) -> dict[str, str]:
    """Win-loss record over the games given. The product gives every game."""
    result = {}
    for team, schedule in games_by_team(games).items():
        wins = sum(1 for game in schedule if game.margin_for(team) > 0)
        result[team] = f"{wins}-{len(schedule) - wins}"
    return result


def split_at_week(games: list[Game], week: int) -> tuple[list[Game], list[Game]]:
    """Games a ranking may see after ``week``, and everything played later."""
    seen = [g for g in games if g.season_type == "regular" and g.week <= week]
    ids = {g.game_id for g in seen}
    return seen, [g for g in games if g.game_id not in ids]


def ratings(games: list[Game]) -> dict[str, float]:
    """Rate every FBS team, in points, with zero at an average FBS team.

    Each game is one equation saying the home team is about this many
    points better than the away team, and ridge regression finds the
    strengths that disagree with the season least. Schedule strength is
    not an input anywhere; it falls out of solving every game at once,
    because a margin against a strong opponent can only be explained by
    being strong yourself.

    FCS teams get their own strengths and their own games, starting well
    below average, so beating a good FCS team is not the same observation
    as beating a bad one. That was the largest lever after the estimator
    itself. Only FBS teams come back.

    Three constants survive from the tuned version in ``research/``: home
    field, the blowout cap, and where FCS teams start. Every team is also
    pulled toward its starting point with the weight of one game, so a
    single result cannot buy a full-strength rating. The README says what
    the rest was worth and what dropping it cost.
    """
    divisions = {}
    for game in games:
        divisions[game.home_team] = game.home_division
        divisions[game.away_team] = game.away_division
    teams = sorted(divisions)
    index = {team: i for i, team in enumerate(teams)}
    matrix = np.eye(len(teams))
    vector = np.array([FCS_START if divisions[t] == "fcs" else 0.0 for t in teams])
    for game in games:
        home, away = index[game.home_team], index[game.away_team]
        margin = max(-CAP, min(CAP, float(game.home_margin)))
        margin -= 0.0 if game.neutral_site else HOME_FIELD
        matrix[home, home] += 1
        matrix[away, away] += 1
        matrix[home, away] -= 1
        matrix[away, home] -= 1
        vector[home] += margin
        vector[away] -= margin
    values = np.linalg.solve(matrix, vector)
    fbs = {
        team: float(values[index[team]]) for team in teams if divisions[team] == "fbs"
    }
    mean = sum(fbs.values()) / len(fbs)
    return {team: value - mean for team, value in fbs.items()}


def _snapshot(games: list[Game]) -> list[list[object]]:
    """One week's ranking rows, best first: team, record, points."""
    points = ratings(games)
    record = records(games)
    return [
        [team, record[team], round(points[team], 2)]
        for team in sorted(points, key=lambda team: points[team], reverse=True)
    ]


def load_ap(path: Path, names: dict[str, str]) -> dict[tuple[int, int], list[str]]:
    """AP top 25 by (season type, week), as schedule team names.

    The poll is a yardstick on the page, never an input to the graph.
    SportsDataverse publishes it in ``cfb_poll_analytics`` files, keyed
    by the same ESPN team IDs the schedules carry.
    """
    polls: dict[tuple[int, int], list[tuple[int, str]]] = {}
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            team = names.get(row["team_id"])
            if row["poll"] != "ap" or not row["rank"] or team is None:
                continue
            key = (int(row["season_type"]), int(row["week"]))
            polls.setdefault(key, []).append((int(row["rank"]), team))
    return {
        key: [team for _, team in sorted(ranked)][:25] for key, ranked in polls.items()
    }


def _ap_for(
    polls: dict[tuple[int, int], list[str]], label: str, week: int
) -> list[str]:
    """Return the poll that reflects games through this snapshot.

    Poll week ``W`` is published before week ``W`` games, so a cut
    after week ``W`` compares against poll ``W + 1``, or the latest
    poll available when the next one has not come out yet. A
    postseason cut takes the final poll when there is one.
    """
    if label.startswith("Post"):
        final = [poll for (kind, _), poll in polls.items() if kind == POSTSEASON]
        if final:
            return final[-1]
    available = [w for kind, w in polls if kind == REGULAR and w <= week + 1]
    return polls[(REGULAR, max(available))] if available else []


def artifact(
    games: list[Game],
    polls: dict[tuple[int, int], list[str]] | None = None,
) -> dict[str, object]:
    """Build what the app reads for one season.

    A ranking snapshot after every week, the AP top 25 beside it for
    comparison, each FBS team's schedule, and ESPN team IDs for logos.
    The app still calls nothing; moving the selectors only picks a
    snapshot that was computed here.
    """
    polls = polls or {}
    regular = [game for game in games if game.season_type == "regular"]
    postseason = [game for game in games if game.season_type == "postseason"]
    cutoffs: list[tuple[str, int, list[Game]]] = [
        (str(week), week, [game for game in regular if game.week <= week])
        for week in sorted({game.week for game in regular})
    ] + [
        (
            f"Post {week}",
            week,
            regular + [game for game in postseason if game.week <= week],
        )
        for week in sorted({game.week for game in postseason})
    ]

    weeks: list[dict[str, object]] = [
        {
            "label": label,
            "teams": _snapshot(seen),
            "ap": _ap_for(polls, label, week),
        }
        for label, week, seen in cutoffs
    ]
    # A game belongs to the first snapshot that can see it, which is how
    # the app knows what a schedule looked like in the selected week.
    first_seen: dict[str, int] = {}
    for index, (_, _, seen) in enumerate(cutoffs):
        for game in seen:
            first_seen.setdefault(game.game_id, index)

    final = cast("list[list[object]]", weeks[-1]["teams"])
    fbs = {str(row[0]) for row in final}
    schedules: dict[str, list[list[object]]] = {team: [] for team in fbs}
    logos: dict[str, str] = {}
    for game in games:
        logos[game.home_team] = game.home_id
        logos[game.away_team] = game.away_id
        for team, opponent in (
            (game.home_team, game.away_team),
            (game.away_team, game.home_team),
        ):
            if team in schedules:
                own = game.home_points if team == game.home_team else game.away_points
                other = game.away_points if team == game.home_team else game.home_points
                schedules[team].append(
                    [first_seen[game.game_id], opponent, f"{own} x {other}"]
                )
    return {
        "season": games[0].season,
        "games": len(games),
        "last_game_date": max(game.start_date for game in games)[:10],
        "logos": {team: logos[team] for team in sorted(logos) if logos[team]},
        "weeks": weeks,
        "schedules": dict(sorted(schedules.items())),
    }


def _season_artifact(data_dir: Path, season: int) -> dict[str, object]:
    """One season from a SportsDataverse data directory."""
    schedule = data_dir / f"cfb_schedules_{season}.csv.gz"
    games = load_csv(schedule, include_fcs=True)
    names: dict[str, str] = {}
    for game in games:
        names[game.home_id] = game.home_team
        names[game.away_id] = game.away_team
    polls = load_ap(data_dir / f"cfb_poll_analytics_{season}.csv", names)
    return artifact(games, polls)


def main() -> None:
    """Write ``artifacts/ranking.json`` from local data or CFBD."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="SportsDataverse schedules CSV")
    parser.add_argument("--season", type=int, help="fetch this season from CFBD")
    parser.add_argument("--data-dir", type=Path, help="SportsDataverse data directory")
    parser.add_argument("--first-season", type=int, default=2010)
    parser.add_argument("--last-season", type=int, default=2026)
    args = parser.parse_args()
    if args.data_dir:
        seasons = [
            _season_artifact(args.data_dir, season)
            for season in range(args.last_season, args.first_season - 1, -1)
        ]
    elif args.csv:
        seasons = [artifact(load_csv(args.csv, include_fcs=True))]
    elif args.season:
        seasons = [artifact(fetch_cfbd(args.season, include_fcs=True))]
    else:
        parser.error("give --data-dir, --csv or --season")
    out = Path("artifacts/ranking.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seasons": seasons,
    }
    out.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    total = sum(int(str(season["games"])) for season in seasons)
    sys.stdout.write(f"wrote {out} ({len(seasons)} seasons, {total} games)\n")


if __name__ == "__main__":
    main()
