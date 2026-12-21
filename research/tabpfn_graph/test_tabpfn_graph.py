"""Offline tests for the frozen designs, their controls and the API guard.

Nothing here touches the network.
The guard test is the important one: a cache miss without a token has to
raise, because that is what keeps a reproduction run from spending cells
by accident.
"""

from typing import TYPE_CHECKING

import numpy as np
import pytest

from college_football_rankings.rankings import Game
from research.ranking_strategies.model import Season
from research.tabpfn_graph.model import (
    Matrix,
    TabPFN,
    id_ridge_ratings,
    least_squares_ratings,
    orthogonalize,
    pure_data,
)

if TYPE_CHECKING:
    from pathlib import Path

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


def round_of(season: int, week: int = 1) -> list[Game]:
    """One week where the earlier team in TEAMS always wins big."""
    return [
        game(TEAMS[i], TEAMS[-1 - i], 14, week, season) for i in range(len(TEAMS) // 2)
    ]


def season_of(season: int, extra: list[Game] | None = None) -> Season:
    """Wrap synthetic games as a season with one shared conference."""
    games = [g for week in (1, 2) for g in round_of(season, week)] + (extra or [])
    return Season(
        fbs=games,
        crossover=[],
        fcs=[],
        conference=dict.fromkeys(TEAMS, "Same"),
    )


def seasons(extra: list[Game] | None = None) -> dict[int, Season]:
    """Two past seasons and a current one, the shape the pure arm wants."""
    return {2014: season_of(2014), 2015: season_of(2015), 2016: season_of(2016, extra)}


def test_pure_context_keeps_identity_inside_one_season() -> None:
    """IDs never repeat across slots, so no program can be recognized."""
    data = pure_data(seasons(), 2016, 8)
    rows = data.matrix.rows
    assert sorted(set(rows[:, 2])) == [0.0, 1.0, 2.0]
    by_slot = [
        set(rows[rows[:, 2] == slot, 0]) | set(rows[rows[:, 2] == slot, 1])
        for slot in (0.0, 1.0, 2.0)
    ]
    assert not by_slot[0] & by_slot[1]
    assert not by_slot[0] & by_slot[2]
    assert not by_slot[1] & by_slot[2]
    # Every game arrives with its swapped twin, targets antisymmetric.
    targets = data.matrix.targets
    assert np.allclose(targets[0::2], -targets[1::2])
    assert np.allclose(rows[0::2, 0], rows[1::2, 1])


def test_pure_queries_are_neutral_and_conference_blind() -> None:
    """Queries ask about strength, not about venue or conference compression."""
    data = pure_data(seasons(), 2016, 8)
    queries = data.matrix.queries
    assert set(queries[:, 3]) == {0.0}  # venue
    assert set(queries[:, 4]) == {0.0}  # same conference, though all share one
    assert len(data.pairs) == len(queries)
    half = len(data.pairs) // 2
    assert data.pairs[half:] == [(b, a) for a, b in data.pairs[:half]]


def test_future_games_do_not_move_the_pure_context_or_the_control() -> None:
    """A result after the cut cannot leak into either frozen ranking."""
    later = seasons(extra=[game("T7", "T0", 50, week=12)])
    assert np.array_equal(
        pure_data(seasons(), 2016, 8).matrix.rows,
        pure_data(later, 2016, 8).matrix.rows,
    )
    assert id_ridge_ratings(seasons(), 2016, 8) == id_ridge_ratings(later, 2016, 8)


def test_id_ridge_ranks_winners_first_without_a_prior() -> None:
    """The control sees capped margins alone and still finds the order."""
    ratings = id_ridge_ratings(seasons(), 2016, 8)
    assert ratings["T0"] > 0 > ratings["T7"]
    assert set(ratings) == set(TEAMS)


def test_least_squares_recovers_known_ratings() -> None:
    """Consistent pair margins come back as the ratings that made them."""
    truth = {"A": 10.0, "B": 3.0, "C": -4.0, "D": -9.0}
    pairs = [(a, b) for a in truth for b in truth if a < b]
    margins = np.array([truth[a] - truth[b] for a, b in pairs])
    ratings = least_squares_ratings(sorted(truth), pairs, margins)
    assert ratings == pytest.approx(truth, abs=1e-4)


def test_orthogonalize_removes_calibration_in_disguise() -> None:
    """A correction that only re-expands the graph leaves nothing behind."""
    graph = {t: float(i * 3 - 9) for i, t in enumerate(TEAMS)}
    expansion = {t: 2.0 + 0.1 * graph[t] for t in TEAMS}
    assert orthogonalize(expansion, graph) == pytest.approx(
        dict.fromkeys(TEAMS, 0.0), abs=1e-9
    )
    real = dict(expansion, T0=expansion["T0"] + 4.0)
    rest = orthogonalize(real, graph)
    assert rest["T0"] > 2.0  # the part the graph cannot explain survives
    assert sum(rest.values()) == pytest.approx(0.0, abs=1e-9)


def test_cache_miss_without_a_token_refuses_to_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No token, no cache entry, no API call: the reproduction stays free."""
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    matrix = Matrix(
        rows=np.zeros((3, 2)), targets=np.zeros(3), queries=np.zeros((1, 2))
    )
    with pytest.raises(RuntimeError, match="refusing to call the API"):
        TabPFN(tmp_path).predict("missing", "0" * 16, matrix)


def test_cached_answers_need_no_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache hit is a file read, and the ledger says what it saved."""
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    (tmp_path / "kept-1111111111111111.json").write_text("[1.5, -2.5]\n")
    tabpfn = TabPFN(tmp_path)
    matrix = Matrix(
        rows=np.zeros((3, 2)), targets=np.zeros(3), queries=np.zeros((2, 2))
    )
    assert tabpfn.predict("kept", "1" * 16, matrix).tolist() == [1.5, -2.5]
    assert tabpfn.calls[0].from_cache
    assert tabpfn.calls[0].cells == 10
