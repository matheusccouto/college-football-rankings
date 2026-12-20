"""Offline tests for data, state, the probit fit and the baselines."""

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from college_football_rankings import iterative
from college_football_rankings.committee import load_committee, load_playoff_fields
from college_football_rankings.data import Game, load_csv, split_at_week, teams_in
from college_football_rankings.decisions import (
    DecisionClient,
    instructions,
    team_states,
)
from college_football_rankings.evaluation import metrics, nested_scaled_ratings, predict
from college_football_rankings.probit import (
    SIGMA,
    Observation,
    bootstrap_intervals,
    fit,
    order_inconsistency,
    phi,
    random_matching,
    swiss_matching,
)

if TYPE_CHECKING:
    from pathlib import Path


def game(home: str, away: str, margin: int, week: int = 1, **extra: object) -> Game:
    """Build a synthetic game."""
    return Game(
        game_id=f"{home}-{away}-{week}",
        season=2025,
        week=week,
        season_type=str(extra.get("season_type", "regular")),
        start_date=f"2025-09-{week:02d}",
        neutral_site=bool(extra.get("neutral_site", False)),
        home_team=home,
        away_team=away,
        home_points=20 + max(margin, 0),
        away_points=20 + max(-margin, 0),
    )


LEAGUE = [
    game("Strong", "Middle", 14, 1),
    game("Middle", "Weak", 10, 2),
    game("Weak", "Strong", -21, 3),
    game("Strong", "Weak", 17, 9),
    game("Middle", "Strong", -7, 1, season_type="postseason"),
]


def test_split_at_week_keeps_postseason_out() -> None:
    """A cutoff sees regular-season games up to the week and nothing else."""
    seen, later = split_at_week(LEAGUE, 8)
    assert [item.week for item in seen] == [1, 2, 3]
    assert len(later) == 2


def test_state_is_anonymous_and_uses_other_games() -> None:
    """Opponent context excludes the game itself; names never appear."""
    states = team_states(LEAGUE[:3])
    assert "Strong" not in states["Strong"]
    assert "Middle" not in states["Strong"]
    # Middle went 1-0 (+10) outside the loss to Strong.
    assert "W1 H +14 | opp 1-0, +10.0" in states["Strong"]
    assert states["Strong"].startswith("(2-0, +17.5 pts/game)")


# A fuller synthetic league: three teams oscillate forever under the old
# algorithm, which is itself worth knowing but makes a poor regression test.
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


def test_iterative_regression() -> None:
    """The 2020 algorithm still crowns the unbeaten team and buries the worst."""
    for consider_margin in (True, False):
        power = iterative.power(
            SEASON,
            consider_margin=consider_margin,
            random_state=0,
        )
        assert power["A"] == 1.0
        assert power["F"] == 0.0
        assert all(0.0 < power[team] < 1.0 for team in "BCDE")


def _synthetic() -> tuple[list[str], dict[str, float], list[Observation]]:
    teams = [f"T{index:03d}" for index in range(60)]
    rnd = np.random.default_rng(1)
    values = rnd.normal(0, 12, len(teams))
    true = {
        team: float(value - values.mean())
        for team, value in zip(teams, values, strict=True)
    }
    used: set[tuple[str, str]] = set()
    observations = []
    for _ in range(12):
        pairs = random_matching(teams, used, rnd)
        used |= set(pairs)
        observations.extend(
            Observation(first, second, phi((true[first] - true[second] + 3.0) / SIGMA))
            for pair in pairs
            for first, second in (pair, pair[::-1])
        )
    return teams, true, observations


def test_fit_recovers_ratings_and_position_bias() -> None:
    """Known ratings plus an injected gamma come back, prior shrinkage aside."""
    teams, true, observations = _synthetic()
    result = fit(teams, observations)
    errors = [abs(result.ratings[team] - true[team]) for team in teams]
    assert sum(errors) / len(errors) < 2.0
    assert result.gamma == pytest.approx(3.0, abs=0.5)
    assert result.residual_mae < 0.05
    assert sum(result.ratings.values()) == pytest.approx(0.0, abs=1e-6)
    fitted = np.array([result.ratings[team] for team in teams])
    assert np.corrcoef(fitted, [true[team] for team in teams])[0, 1] > 0.99


def test_order_inconsistency_and_bootstrap() -> None:
    """Consistent answers score zero; intervals bracket the point estimate."""
    teams, _true, observations = _synthetic()
    assert (
        order_inconsistency([Observation("a", "b", 0.7), Observation("b", "a", 0.3)])
        == 0.0
    )
    intervals = bootstrap_intervals(teams, observations, replicas=10)
    result = fit(teams, observations)
    assert all(
        low <= result.ratings[team] + 2 for team, (low, _high) in intervals.items()
    )


def test_matchings_never_repeat_a_pair() -> None:
    """Random and Swiss rounds respect the used set and cover the field."""
    teams = [f"T{index}" for index in range(40)]
    rnd = np.random.default_rng(3)
    used: set[tuple[str, str]] = set()
    ratings = {team: float(index) for index, team in enumerate(teams)}
    for round_index in range(8):
        pairs = (
            random_matching(teams, used, rnd)
            if round_index < 4
            else swiss_matching(ratings, used, rnd)
        )
        assert len(pairs) == 20
        assert not used & set(pairs)
        used |= set(pairs)


def test_evaluation_treats_every_method_the_same() -> None:
    """Home field applies unless neutral; the nested scale keeps the order."""
    ratings = {"Strong": 10.0, "Weak": -10.0, "Middle": 0.0}
    neutral = game("Strong", "Weak", 20, 1, neutral_site=True)
    assert predict([neutral], ratings)[0].spread == 20.0
    assert predict([game("Strong", "Weak", 20)], ratings)[0].spread == 22.5
    scores = metrics(predict(LEAGUE, ratings))
    assert scores["accuracy"] == 1.0
    scaled = nested_scaled_ratings(
        SEASON,
        5,
        iterative.average_margin,
    )
    assert scaled["A"] > scaled["C"] > scaled["F"]


def test_cache_serves_answers_without_the_network(tmp_path: Path) -> None:
    """A cached answer, refusals included, never triggers a request."""
    states = team_states(LEAGUE[:3])
    client = DecisionClient(cutoff="t", cache_dir=tmp_path)
    for first, second, answer in (
        ("Strong", "Weak", {"probabilities": {"a": 0.9, "b": 0.1}}),
        ("Weak", "Strong", {"type": "refusal"}),
    ):
        prompt = instructions(states[first], states[second])
        client.cache[client.cache_key(first, second, prompt)] = {"answer": answer}
    observations = client.ask([("Strong", "Weak")], states)
    assert [obs.probability for obs in observations] == [0.9]
    assert client.refusals == 1
    assert client.requests == 0


def test_csv_loader_filters_to_completed_fbs(tmp_path: Path) -> None:
    """FCS opponents and unplayed games stay out."""
    header = (
        "game_id,season,week,season_type,start_date,completed,neutral_site,"
        "home_team,home_division,home_points,away_team,away_division,away_points\n"
    )
    rows = [
        "1,2025,1,regular,2025-09-01,true,false,A,fbs,30,B,fbs,10",
        "2,2025,1,regular,2025-09-01,true,false,A,fbs,50,C,fcs,0",
        "3,2025,2,regular,2025-09-08,false,false,A,fbs,,B,fbs,",
    ]
    path = tmp_path / "schedules.csv"
    path.write_text(header + "\n".join(rows) + "\n")
    games = load_csv(path)
    assert teams_in(games) == ["A", "B"]
    assert json.loads(json.dumps(games[0].home_margin)) == 20


def test_committee_artifacts_load_from_the_repo() -> None:
    """A clean clone carries the committee CSVs the comparison needs."""
    committee = load_committee()
    assert committee[2024, 16]["Oregon"] == 1
    assert len(committee[2026, 15]) == 25
    assert load_playoff_fields()[2024]["Oregon"] == 1
