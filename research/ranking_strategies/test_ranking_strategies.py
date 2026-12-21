"""Offline tests for the full graph and the labeled program arm."""

from college_football_rankings.rankings import Game
from research.ranking_strategies.model import Season, full_graph, ridge_fbs


def game(home: str, away: str, margin: int, week: int = 1, season: int = 2020) -> Game:
    """Build a synthetic neutral game."""
    return Game(
        game_id=f"{season}-{home}-{away}-{week}",
        season=season,
        week=week,
        season_type="regular",
        start_date=f"{season}-09-01",
        neutral_site=True,
        home_team=home,
        away_team=away,
        home_points=20 + max(margin, 0),
        away_points=20 + max(-margin, 0),
    )


def season(
    fbs: list[Game], crossover: list[Game] | None = None, fcs: list[Game] | None = None
) -> Season:
    """Wrap synthetic games as a season with no conference labels."""
    return Season(fbs=fbs, crossover=crossover or [], fcs=fcs or [], conference={})


def test_fcs_games_identify_the_crossover_opponent() -> None:
    """Beating the FCS team that beats other FCS teams counts for more."""
    fbs = [game("A", "B", 0), game("C", "D", 0, 2)]
    crossover = [game("A", "Good", 14, 3), game("C", "Bad", 14, 3)]
    fcs = [game("Good", "Bad", 28, 2), game("Good", "Bad", 21, 4)]
    ratings = full_graph({2020: season(fbs, crossover, fcs)}, 2020, 8)
    assert ratings["A"] > ratings["C"]
    assert set(ratings) == {"A", "B", "C", "D"}  # FCS nodes stay internal


def test_future_games_do_not_move_a_cutoff() -> None:
    """A result after the cut cannot leak into the frozen ranking."""
    early = [game("A", "B", 10), game("C", "D", -7, 2)]
    later = [*early, game("A", "C", -50, 12)]
    assert full_graph({2020: season(early)}, 2020, 8) == full_graph(
        {2020: season(later)}, 2020, 8
    )


def test_program_prior_is_the_only_identity_channel() -> None:
    """Last season moves the labeled arm and nothing else."""
    past = season([game("A", "B", 35, season=2019), game("C", "D", 0, 2, 2019)])
    now = season([game("A", "B", 0), game("C", "D", 0, 2)])
    seasons = {2019: past, 2020: now}
    plain = full_graph(seasons, 2020, 8)
    labeled = full_graph(seasons, 2020, 8, program=True)
    assert plain["A"] == plain["C"]
    assert labeled["A"] > labeled["C"]


def test_ridge_shrinks_what_massey_leaves_alone() -> None:
    """One blowout should not buy a full-strength rating."""
    seasons = {2020: season([game("A", "B", 40), game("C", "D", 0, 2)])}
    assert (
        ridge_fbs(seasons, 2020, 8)["A"] < ridge_fbs(seasons, 2020, 8, lam=0.001)["A"]
    )
