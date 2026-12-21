"""The 2020 algorithm and the scoring every experiment shares."""

from college_football_rankings.rankings import Game
from research.baselines import average_margin, power
from research.evaluation import metrics, nested_scaled_ratings, predict


def game(home: str, away: str, margin: int, week: int = 1, **extra: object) -> Game:
    """Build a synthetic game."""
    return Game(
        game_id=f"{home}-{away}-{week}",
        season=2025,
        week=week,
        season_type="regular",
        start_date=f"2025-09-{week:02d}",
        neutral_site=bool(extra.get("neutral_site", False)),
        home_team=home,
        away_team=away,
        home_points=20 + max(margin, 0),
        away_points=20 + max(-margin, 0),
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


def test_power_crowns_the_unbeaten_team() -> None:
    """Both variants agree on the extremes and stay inside 0-1."""
    for consider_margin in (True, False):
        values = power(SEASON, consider_margin=consider_margin)
        assert values["A"] == 1.0
        assert values["F"] == 0.0
        assert all(0.0 < values[team] < 1.0 for team in "BCDE")


def test_scoring_treats_every_method_the_same() -> None:
    """Home field applies unless neutral; the nested scale keeps the order."""
    values = {"A": 10.0, "F": -10.0}
    assert predict([game("A", "F", 20, neutral_site=True)], values)[0].spread == 20.0
    assert predict([game("A", "F", 20)], values)[0].spread == 22.5
    assert metrics(predict([game("A", "F", 20)], values))["accuracy"] == 1.0
    scaled = nested_scaled_ratings(SEASON, 5, average_margin)
    assert scaled["A"] > scaled["C"] > scaled["F"]
