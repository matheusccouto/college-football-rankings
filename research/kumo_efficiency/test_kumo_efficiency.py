"""Offline tests for the table's honesty, the AP censoring and the split.

The important tests are the negative ones. The play-by-play source does
contain spreads and ready-made EPA, the poll must never become a
feature, 2024/25 must stay unloadable, and a state at a cut must not
move when a later game changes. Each of those would quietly invalidate
the round if it broke, so each gets a test rather than a promise.
"""

from pathlib import Path

import pytest

from college_football_rankings.rankings import Game
from research.kumo_efficiency.ap import ap_cut, censored_games
from research.kumo_efficiency.evaluate import CONFIRMATION, DEVELOPMENT
from research.kumo_efficiency.model import Data, Design, table
from research.kumo_efficiency.pbp import COLUMNS, FORBIDDEN
from research.kumo_efficiency.run import FROZEN, LEAN
from research.ranking_strategies.model import Season

TEAMS = [f"T{i}" for i in range(8)]


def game(home: str, away: str, margin: int, week: int = 1, season: int = 2016) -> Game:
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


def season_of(season: int, extra: list[Game] | None = None) -> Season:
    """Wrap synthetic rounds as a season."""
    games = [
        game(TEAMS[i], TEAMS[(i + week) % 8], 10 - i, week, season)
        for week in range(1, 13)
        for i in range(4)
    ] + (extra or [])
    return Season(fbs=games, crossover=[], fcs=[], conference=dict.fromkeys(TEAMS, "X"))


def data_of(extra: list[Game] | None = None) -> Data:
    """Three synthetic seasons, no files behind them."""
    data = Data(Path("/nonexistent"))
    data.seasons = {
        s: season_of(s, extra if s == 2016 else None) for s in range(2014, 2017)
    }
    # No box or play-by-play behind synthetic seasons, said out loud now
    # that a missing file is an error rather than an empty season.
    data.box_cache = {season: {} for season in data.seasons}
    data.pbp_cache = {season: {} for season in data.seasons}
    return data


def test_pbp_allowlist_carries_nothing_modeled_or_priced() -> None:
    """No allowlisted column may match the negative list."""
    for column in COLUMNS:
        lowered = column.lower()
        assert not [word for word in FORBIDDEN if word in lowered], column


def test_2024_and_2025_cannot_load() -> None:
    """The untouched test stays untouched because the code refuses it."""
    with pytest.raises(ValueError, match="does not touch"):
        Data(Path("/nonexistent")).load(last=2024)


def test_splits_never_score_2020_or_later_seasons() -> None:
    """Development and confirmation stay inside the declared protocol."""
    assert {s for s, _ in DEVELOPMENT} == set(range(2010, 2018))
    assert {s for s, _ in CONFIRMATION} == {2018, 2019, 2021, 2022, 2023}


def test_frozen_features_carry_no_identity_or_poll() -> None:
    """Names, conferences, polls and ratings stay out of the headline table."""
    banned = ("team", "conf", "poll", "rank", "rating", "spread", "epa", "id")
    for feature in (str(name) for name in LEAN):
        assert not [word for word in banned if word in feature], feature
    assert FROZEN.representation == "both"


def test_state_at_a_cut_ignores_later_games() -> None:
    """A blowout after the cut must not move any state at the cut."""
    plain = data_of().states(2016, 8)
    shocked = data_of([game("T0", "T1", 70, week=11, season=2016)]).states(2016, 8)
    assert plain == shocked


def test_training_rows_come_from_strictly_earlier_seasons() -> None:
    """Every training origin predates the cut's season."""
    design = Design("t", ("margin", "win_pct"), first_training=2014, rounds=2)
    built = table(data_of(), design, 2016, 8)
    assert built.origins
    assert all(past < 2016 for past, _, _, _ in built.origins)
    assert len(built.origins) == len(built.rows)


def test_ap_censors_unranked_instead_of_tying_them() -> None:
    """Two unranked teams carry no AP opinion and leave the comparison."""
    poll = {"T0": 1, "T1": 2}
    games = [
        game("T0", "T1", 7),
        game("T0", "T5", 7),
        game("T5", "T6", 7),
    ]
    groups = censored_games(games, poll)
    assert len(groups["both_ranked"]) == 1
    assert len(groups["either_ranked"]) == 2


def test_ap_cut_scores_everyone_on_the_same_censored_games() -> None:
    """Kumo, the graph and the AP see identical future sets."""
    poll = {"T0": 1, "T1": 2}
    games = [game("T0", "T1", 7), game("T5", "T6", 7), game("T1", "T5", -3)]
    methods = {
        "kumo": {t: float(8 - i) for i, t in enumerate(TEAMS)},
        "graph": {t: float(i) for i, t in enumerate(TEAMS)},
    }
    cut = ap_cut(games, poll, methods)
    both = cut["future_both_ranked"]
    either = cut["future_either_ranked"]
    assert isinstance(both, dict)
    assert isinstance(either, dict)
    assert both["n_games"] == 1
    assert either["n_games"] == 2
    ap_either = either["ap"]
    assert isinstance(ap_either, dict)
    # The poll put T1 above unranked T5 and T5 won, so the AP goes 1 of 2.
    assert ap_either["hits"] == 1
