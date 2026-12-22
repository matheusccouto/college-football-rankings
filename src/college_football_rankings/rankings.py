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

import httpx
import numpy as np

HOME_FIELD = 2.5
# Blowouts stop counting here. Without a cap, running up the score on a
# weak FCS team buys rating the rest of the schedule never confirms.
CAP = 45.0
# Where an FCS team starts, in points below an average FBS team. Its own
# games move it from there, which is the point of giving it a node.
FCS_START = -26.0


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


def _snapshot(games: list[Game]) -> list[dict[str, object]]:
    """One week's ranking rows, best first."""
    points = ratings(games)
    record = records(games)
    return [
        {
            "rank": rank,
            "team": team,
            "record": record[team],
            "points": round(points[team], 2),
        }
        for rank, team in enumerate(
            sorted(points, key=lambda team: points[team], reverse=True),
            start=1,
        )
    ]


def artifact(games: list[Game]) -> dict[str, object]:
    """Build what the app reads: a ranking per week, plus schedules.

    The old page let you move through the season and look at a team's
    schedule, so the artifact carries a snapshot after every week and
    each FBS team's games. The app still calls nothing; moving the week
    slider only picks a snapshot that was computed here.
    """
    regular = [game for game in games if game.season_type == "regular"]
    postseason = [game for game in games if game.season_type == "postseason"]
    cutoffs: list[tuple[str, list[Game]]] = [
        (str(week), [game for game in regular if game.week <= week])
        for week in sorted({game.week for game in regular})
    ] + [
        (
            f"Post {week}",
            regular + [game for game in postseason if game.week <= week],
        )
        for week in sorted({game.week for game in postseason})
    ]

    snapshots = [_snapshot(seen) for _, seen in cutoffs]
    weeks: list[dict[str, object]] = [
        {"label": label, "teams": teams}
        for (label, _), teams in zip(cutoffs, snapshots, strict=True)
    ]
    # A game belongs to the first snapshot that can see it, which is how
    # the app knows what a schedule looked like in the selected week.
    first_seen: dict[str, int] = {}
    for index, (_, seen) in enumerate(cutoffs):
        for game in seen:
            first_seen.setdefault(game.game_id, index)

    final = snapshots[-1]
    fbs = {str(row["team"]) for row in final}
    schedules: dict[str, list[dict[str, object]]] = {team: [] for team in fbs}
    for game in games:
        for team, opponent in (
            (game.home_team, game.away_team),
            (game.away_team, game.home_team),
        ):
            if team in schedules:
                own = game.home_points if team == game.home_team else game.away_points
                other = game.away_points if team == game.home_team else game.home_points
                schedules[team].append(
                    {
                        "week": first_seen[game.game_id],
                        "opponent": opponent,
                        "score": f"{own} x {other}",
                    },
                )
    return {
        "season": games[0].season,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "games": len(games),
        "last_game_date": max(game.start_date for game in games)[:10],
        "teams": final,
        "weeks": weeks,
        "schedules": dict(sorted(schedules.items())),
    }


def main() -> None:
    """Write ``artifacts/ranking.json`` from CFBD or a local CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="SportsDataverse schedules CSV")
    parser.add_argument("--season", type=int, help="fetch this season from CFBD")
    args = parser.parse_args()
    if args.csv:
        games = load_csv(args.csv, include_fcs=True)
    elif args.season:
        games = fetch_cfbd(args.season, include_fcs=True)
    else:
        parser.error("give --csv or --season")
    out = Path("artifacts/ranking.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact(games), indent=2) + "\n")
    sys.stdout.write(f"wrote {out} ({len(games)} games)\n")


if __name__ == "__main__":
    main()
