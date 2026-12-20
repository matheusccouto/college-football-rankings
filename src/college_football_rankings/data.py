"""Game data behind one small boundary.

Production reads the College Football Data (CFBD) REST API with a thin
client. The backtest reads local SportsDataverse schedule CSVs. Both return
the same ``Game`` dataclass, so nothing downstream knows the source.

Scope is FBS against FBS everywhere: the state the model sees, the
baselines, and the evaluation. Games against FCS opponents say little that
compares cleanly, and the opponent context we show would be meaningless.
"""

import csv
import gzip
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from pathlib import Path

CFBD_BASE_URL = "https://api.collegefootballdata.com"


@dataclass(frozen=True)
class Game:
    """One completed FBS against FBS game."""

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

    @property
    def home_margin(self) -> int:
        """Home points minus away points."""
        return self.home_points - self.away_points

    def margin_for(self, team: str) -> int:
        """Margin from ``team``'s point of view."""
        return self.home_margin if team == self.home_team else -self.home_margin

    def opponent_of(self, team: str) -> str:
        """Return the other team in the game."""
        return self.away_team if team == self.home_team else self.home_team

    def venue_for(self, team: str) -> str:
        """``H``, ``A`` or ``N`` from ``team``'s point of view."""
        if self.neutral_site:
            return "N"
        return "H" if team == self.home_team else "A"

    @property
    def week_label(self) -> str:
        """Short week label, with postseason weeks marked ``P``."""
        prefix = "P" if self.season_type == "postseason" else "W"
        return f"{prefix}{self.week}"


def _truthy(value: object) -> bool:
    return value is True or (isinstance(value, str) and value.lower() == "true")


def load_csv(path: Path) -> list[Game]:
    """Load completed FBS games from a SportsDataverse schedules CSV."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    games = []
    for row in rows:
        if not _truthy(row["completed"]):
            continue
        if row["home_division"] != "fbs" or row["away_division"] != "fbs":
            continue
        if not row["home_points"] or not row["away_points"]:
            continue
        games.append(
            Game(
                game_id=row["game_id"],
                season=int(row["season"]),
                week=int(row["week"]),
                season_type=row["season_type"],
                start_date=row["start_date"],
                neutral_site=_truthy(row["neutral_site"]),
                home_team=row["home_team"],
                away_team=row["away_team"],
                home_points=int(float(row["home_points"])),
                away_points=int(float(row["away_points"])),
            ),
        )
    return sorted(games, key=lambda game: (game.start_date, game.game_id))


def _field(row: dict[str, object], *names: str) -> object:
    for name in names:
        if row.get(name) is not None:
            return row[name]
    return None


def _cfbd_game(row: dict[str, object]) -> Game | None:
    if not _truthy(_field(row, "completed")):
        return None
    home_class = _field(row, "homeClassification", "home_classification")
    away_class = _field(row, "awayClassification", "away_classification")
    if str(home_class).lower() != "fbs" or str(away_class).lower() != "fbs":
        return None
    home_points = _field(row, "homePoints", "home_points")
    away_points = _field(row, "awayPoints", "away_points")
    if not isinstance(home_points, int) or not isinstance(away_points, int):
        return None
    season = _field(row, "season")
    week = _field(row, "week")
    if not isinstance(season, int) or not isinstance(week, int):
        return None
    return Game(
        game_id=str(_field(row, "id", "game_id")),
        season=season,
        week=week,
        season_type=str(_field(row, "seasonType", "season_type")),
        start_date=str(_field(row, "startDate", "start_date")),
        neutral_site=_truthy(_field(row, "neutralSite", "neutral_site")),
        home_team=str(_field(row, "homeTeam", "home_team")),
        away_team=str(_field(row, "awayTeam", "away_team")),
        home_points=home_points,
        away_points=away_points,
    )


def fetch_cfbd(season: int, api_key: str | None = None) -> list[Game]:
    """Fetch one season of completed FBS games from CFBD.

    The key comes from ``CFBD_KEY`` when not passed in. Nothing here runs at
    import time, so the app can import this module without a key.
    """
    key = api_key or os.environ.get("CFBD_KEY", "")
    if not key:
        msg = "CFBD_KEY is not set; get a free key at collegefootballdata.com/key"
        raise RuntimeError(msg)
    games: list[Game] = []
    with httpx.Client(
        base_url=CFBD_BASE_URL,
        headers={"Authorization": f"Bearer {key}"},
        timeout=60.0,
    ) as client:
        for season_type in ("regular", "postseason"):
            response = client.get(
                "/games",
                params={
                    "year": season,
                    "seasonType": season_type,
                    "division": "fbs",
                },
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                msg = "CFBD /games did not return a list"
                raise TypeError(msg)
            games.extend(
                game
                for row in payload
                if isinstance(row, dict) and (game := _cfbd_game(row)) is not None
            )
    return sorted(games, key=lambda game: (game.start_date, game.game_id))


def teams_in(games: list[Game]) -> list[str]:
    """Sorted team names appearing in ``games``."""
    return sorted(
        {game.home_team for game in games} | {game.away_team for game in games}
    )


def games_by_team(games: list[Game]) -> dict[str, list[Game]]:
    """Each team's games, in the order ``games`` carries them."""
    by_team: dict[str, list[Game]] = {team: [] for team in teams_in(games)}
    for game in games:
        by_team[game.home_team].append(game)
        by_team[game.away_team].append(game)
    return by_team


def split_at_week(games: list[Game], week: int) -> tuple[list[Game], list[Game]]:
    """Split a season after regular-season ``week``.

    The first part is what a ranking may see. The second part is everything
    played later, regular season and postseason alike, which is what the
    backtest scores against.
    """
    seen = [
        game for game in games if game.season_type == "regular" and game.week <= week
    ]
    seen_ids = {game.game_id for game in seen}
    later = [game for game in games if game.game_id not in seen_ids]
    return seen, later
