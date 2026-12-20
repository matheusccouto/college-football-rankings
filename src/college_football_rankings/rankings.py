"""Games, the 2020 iterative ranker, and honest scoring of any ratings.

FBS against FBS only, everywhere. Experiments under ``research/`` import
this module instead of carrying their own data or evaluation code.
"""

import argparse
import csv
import gzip
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable

# Margin spread given the spread (Sides & Harvill, arXiv:2212.08116) and a
# fixed home field, shared by every method anyone scores here.
SIGMA = 15.5
HOME_FIELD = 2.5
TOLERANCE = 1e-6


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


def _game(row: dict[str, object]) -> Game | None:
    """Build a game from normalized keys, or skip incomplete and FCS rows."""
    if str(row.get("completed")).lower() != "true":
        return None
    if str(row.get("homeclassification", row.get("homedivision"))).lower() != "fbs":
        return None
    if str(row.get("awayclassification", row.get("awaydivision"))).lower() != "fbs":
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
    )


def _normalized(rows: list[dict[str, object]]) -> list[Game]:
    games = [
        game
        for row in rows
        if (game := _game({k.lower().replace("_", ""): v for k, v in row.items()}))
    ]
    return sorted(games, key=lambda game: (game.start_date, game.game_id))


def load_csv(path: Path) -> list[Game]:
    """Load completed FBS games from a SportsDataverse schedules CSV."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", newline="") as handle:
            return _normalized(list(csv.DictReader(handle)))
    with path.open(newline="") as handle:
        return _normalized(list(csv.DictReader(handle)))


def fetch_cfbd(season: int) -> list[Game]:
    """Fetch one season from CFBD, using ``CFBD_KEY``."""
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
        for season_type in ("regular", "postseason"):
            response = client.get(
                "/games",
                params={"year": season, "seasonType": season_type, "division": "fbs"},
            )
            response.raise_for_status()
            rows.extend(response.json())
    return _normalized(rows)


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
    """Win-loss record over FBS games alone, so FCS wins do not count."""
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


def power(games: list[Game], *, consider_margin: bool = False) -> dict[str, float]:
    """Iterate the 2020 algorithm to equilibrium, power in 0-1.

    Beating a strong opponent earns more than beating a weak one, and
    losing to a weak one costs more. Everyone starts at 0.5; the 2020
    version started random, and the equilibrium does not care.
    """
    by_team = games_by_team(games)
    current = dict.fromkeys(by_team, 0.5)
    for _ in range(1000):
        future = {}
        for team, schedule in by_team.items():
            total = 0.0
            for game in schedule:
                margin = float(game.margin_for(team))
                if not consider_margin:
                    margin = max(-1.0, min(1.0, margin))
                opponent = current[game.opponent_of(team)]
                total += (opponent if margin > 0 else 1 - opponent) * margin
            future[team] = total
        low, high = min(future.values()), max(future.values())
        future = (
            dict.fromkeys(future, 0.5)
            if high == low
            else {t: (v - low) / (high - low) for t, v in future.items()}
        )
        moved = max(abs(future[t] - current[t]) for t in current)
        current = future
        if moved < TOLERANCE:
            return current
    msg = "not enough games played to find equilibrium"
    raise RuntimeError(msg)


def average_margin(games: list[Game]) -> dict[str, float]:
    """Return the dumb baseline: mean margin, no schedule credit."""
    return {
        team: sum(g.margin_for(team) for g in schedule) / len(schedule)
        for team, schedule in games_by_team(games).items()
    }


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


def artifact(games: list[Game]) -> dict[str, object]:
    """Build the ranking the app reads: iterative power with margin, in points."""
    last_regular = max(g.week for g in games if g.season_type == "regular")
    points = nested_scaled_ratings(
        games,
        last_regular,
        lambda subset: power(subset, consider_margin=True),
    )
    order = sorted(points, key=lambda t: points[t], reverse=True)
    record = records(games)
    return {
        "season": games[0].season,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "games": len(games),
        "last_game_date": max(g.start_date for g in games)[:10],
        "teams": [
            {
                "rank": i + 1,
                "team": team,
                "record": record[team],
                "points": round(points[team], 2),
            }
            for i, team in enumerate(order)
        ],
    }


def main() -> None:
    """Write ``artifacts/ranking.json`` from CFBD or a local CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="SportsDataverse schedules CSV")
    parser.add_argument("--season", type=int, help="fetch this season from CFBD")
    args = parser.parse_args()
    if args.csv:
        games = load_csv(args.csv)
    elif args.season:
        games = fetch_cfbd(args.season)
    else:
        parser.error("give --csv or --season")
    out = Path("artifacts/ranking.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact(games), indent=2) + "\n")
    sys.stdout.write(f"wrote {out} ({len(games)} games)\n")


if __name__ == "__main__":
    main()
