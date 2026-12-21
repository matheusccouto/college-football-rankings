"""Offline tests for raw features, temporal training rows and the graph."""

from college_football_rankings.rankings import Game
from research.tabpfn.model import FEATURES, round_robin, team_features, training_rows


def game(home: str, away: str, margin: int, week: int) -> Game:
    """Build a synthetic game."""
    return Game(
        game_id=f"{home}-{away}-{week}",
        season=2020,
        week=week,
        season_type="regular",
        start_date=f"2020-09-{week:02d}",
        neutral_site=False,
        home_team=home,
        away_team=away,
        home_points=20 + max(margin, 0),
        away_points=20 + max(-margin, 0),
    )


def test_opponent_context_excludes_the_game_itself() -> None:
    """A blowout does not make its own opponent look weak in the matrix."""
    games = [
        game("Strong", "Middle", 14, 1),
        game("Middle", "Weak", 10, 2),
        game("Weak", "Strong", -21, 3),
    ]
    features = team_features(games)
    opponent_margin = FEATURES.index("opponent_margin")
    # Middle was +10 in its other game, Weak -10 in its other game.
    assert features["Strong"][opponent_margin] == 0.0
    assert features["Strong"][FEATURES.index("margin")] == 17.5


def test_training_rows_never_see_the_future() -> None:
    """Changing a later result cannot move an earlier row."""
    teams = ["A", "B", "C", "D", "E", "F"]
    early = [
        game(teams[i], teams[-1 - i], 7 * (i + 1), week)
        for week in (1, 2, 3)
        for i in range(3)
    ]
    target = game("A", "B", 3, 4)
    rows, labels = training_rows({2020: [*early, target]})
    changed, _ = training_rows({2020: [*early, target, game("A", "B", -40, 5)]})
    assert rows == changed[: len(rows)]
    assert labels[-1] == 1


def test_round_robin_gives_every_team_the_same_work() -> None:
    """No pair repeats, and an odd field still stays balanced."""
    teams = [f"T{i}" for i in range(41)]
    pairs = round_robin(teams, rounds=10)
    assert len(pairs) == len({frozenset(pair) for pair in pairs})
    counts = [sum(team in pair for pair in pairs) for team in teams]
    assert max(counts) - min(counts) <= 1
