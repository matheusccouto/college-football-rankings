"""The graph ranking and the data boundary around it."""

from dataclasses import replace
from typing import TYPE_CHECKING

from college_football_rankings.rankings import (
    Game,
    artifact,
    load_csv,
    ratings,
    records,
    split_at_week,
    teams_in,
)

if TYPE_CHECKING:
    from pathlib import Path


def game(home: str, away: str, margin: int, week: int = 1, **extra: object) -> Game:
    """Build a synthetic game."""
    return Game(
        game_id=f"{home}-{away}-{week}-{extra.get('season_type', '')}",
        season=2025,
        week=week,
        season_type=str(extra.get("season_type", "regular")),
        start_date=f"2025-09-{week:02d}",
        neutral_site=bool(extra.get("neutral_site", True)),
        home_team=home,
        away_team=away,
        home_points=20 + max(margin, 0),
        away_points=20 + max(-margin, 0),
        home_division=str(extra.get("home_division", "fbs")),
        away_division=str(extra.get("away_division", "fbs")),
    )


SEASON = [
    game("A", "B", 10, 1),
    game("C", "D", 7, 1),
    game("E", "F", 3, 1),
    game("A", "C", 14, 2),
    game("B", "E", 6, 2),
    game("D", "F", 12, 2),
    game("A", "D", 20, 3),
    game("B", "C", -4, 3),
    game("E", "F", -2, 3),
    game("A", "E", 17, 4),
    game("B", "D", 9, 4),
    game("C", "F", 15, 4),
    game("A", "F", 24, 5),
    game("B", "F", 11, 5),
    game("C", "E", 5, 5),
]


def test_the_unbeaten_team_leads_and_zero_is_average() -> None:
    """Schedule strength falls out of solving every game at once."""
    values = ratings(SEASON)
    assert max(values, key=lambda team: values[team]) == "A"
    assert min(values, key=lambda team: values[team]) == "F"
    assert abs(sum(values.values())) < 1e-9


def test_a_good_fcs_opponent_is_worth_more_than_a_bad_one() -> None:
    """FCS teams carry their own strength, and only FBS teams come back."""
    games = [
        game("A", "B", 0, 1),
        game("C", "D", 0, 1),
        game("A", "Good", 14, 2, away_division="fcs"),
        game("C", "Bad", 14, 2, away_division="fcs"),
        game("Good", "Bad", 28, 3, home_division="fcs", away_division="fcs"),
    ]
    values = ratings(games)
    assert values["A"] > values["C"]
    assert set(values) == {"A", "B", "C", "D"}
    assert records(games)["A"] == "1-1"  # the FCS win is a real win


def test_blowouts_and_home_field_stop_where_the_constants_say() -> None:
    """Past the cap nothing moves, and a home win earns less than a road win."""
    blowout = [game("A", "B", 45, 1), game("C", "D", 0, 1)]
    worse = [replace(blowout[0], home_points=120), blowout[1]]
    assert ratings(blowout) == ratings(worse)
    home = [game("A", "B", 10, 1, neutral_site=False), game("C", "D", 10, 1)]
    assert ratings(home)["A"] < ratings(home)["C"]


def test_split_at_week_keeps_postseason_out() -> None:
    """A cutoff sees regular-season games up to the week and nothing else."""
    games = [*SEASON, game("A", "B", 7, 1, season_type="postseason")]
    seen, later = split_at_week(games, 3)
    assert max(item.week for item in seen) == 3
    assert len(seen) + len(later) == len(games)


def test_csv_loader_keeps_the_experiments_on_fbs_unless_asked(tmp_path: Path) -> None:
    """The product wants FCS games; frozen experiments must not move."""
    path = tmp_path / "schedules.csv"
    path.write_text(
        "game_id,season,week,season_type,start_date,completed,neutral_site,"
        "home_team,home_division,home_points,away_team,away_division,away_points\n"
        "1,2025,1,regular,2025-09-01,true,false,A,fbs,30,B,fbs,10\n"
        "2,2025,1,regular,2025-09-01,true,false,A,fbs,50,C,fcs,0\n"
        "3,2025,2,regular,2025-09-08,false,false,A,fbs,,B,fbs,\n"
        "4,2025,2,regular,2025-09-08,true,false,C,fcs,20,D,ii,0\n"
    )
    assert teams_in(load_csv(path)) == ["A", "B"]
    assert teams_in(load_csv(path, include_fcs=True)) == ["A", "B", "C"]


def test_artifact_carries_a_snapshot_per_week_and_yardsticks() -> None:
    """The page moves through the season without recomputing anything."""
    games = [*SEASON, game("A", "B", 7, 1, season_type="postseason")]
    built = artifact(games, {(2, 2): ["A", "B"], (3, 1): ["A"]}, {(2, 4): ["B"]})
    weeks = built["weeks"]
    assert isinstance(weeks, list)
    assert [week["label"] for week in weeks] == ["1", "2", "3", "4", "5", "Post 1"]
    assert weeks[0]["ap"] == ["A", "B"]  # poll after week 1
    assert weeks[-1]["ap"] == ["A"]  # final poll
    assert weeks[0]["committee"] == []  # nothing published yet
    assert weeks[2]["committee"] == ["B"]  # first committee ranking
    assert weeks[-1]["committee"] == ["B"]  # selection ranking stands
    assert weeks[0]["teams"][0][1].count("-") == 1  # team and record only
    assert len(weeks[0]["teams"][0]) == 2
    assert "schedules" not in built
