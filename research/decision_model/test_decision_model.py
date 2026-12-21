"""Offline tests for the anonymous state, the probit fit and the cache."""

from typing import TYPE_CHECKING

import numpy as np
import pytest

from college_football_rankings.rankings import Game
from research.decision_model.evaluate import load_committee, load_playoff_fields
from research.decision_model.model import (
    DecisionClient,
    instructions,
    random_matching,
    swiss_matching,
    team_states,
)
from research.evaluation import win_probability
from research.probit import (
    Observation,
    bootstrap_intervals,
    fit,
    order_inconsistency,
)

if TYPE_CHECKING:
    from pathlib import Path


def game(home: str, away: str, margin: int, week: int = 1) -> Game:
    """Build a synthetic game."""
    return Game(
        game_id=f"{home}-{away}-{week}",
        season=2025,
        week=week,
        season_type="regular",
        start_date=f"2025-09-{week:02d}",
        neutral_site=False,
        home_team=home,
        away_team=away,
        home_points=20 + max(margin, 0),
        away_points=20 + max(-margin, 0),
    )


LEAGUE = [
    game("Strong", "Middle", 14, 1),
    game("Middle", "Weak", 10, 2),
    game("Weak", "Strong", -21, 3),
]


def test_state_is_anonymous_and_uses_other_games() -> None:
    """Opponent context excludes the game itself; names never appear."""
    states = team_states(LEAGUE)
    assert "Strong" not in states["Strong"]
    assert "Middle" not in states["Strong"]
    # Middle went 1-0 (+10) outside the loss to Strong.
    assert "W1 H +14 | opp 1-0, +10.0" in states["Strong"]
    assert states["Strong"].startswith("(2-0, +17.5 pts/game)")
    assert team_states(LEAGUE, named=True)["Strong"].startswith("(Strong, 2-0")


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
            Observation(
                first, second, win_probability(true[first] - true[second] + 3.0)
            )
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
    """Consistent answers score zero; intervals have width and bracket the fit."""
    teams, _true, observations = _synthetic()
    assert (
        order_inconsistency([Observation("a", "b", 0.7), Observation("b", "a", 0.3)])
        == 0.0
    )
    intervals = bootstrap_intervals(teams, observations, replicas=10)
    result = fit(teams, observations)
    assert all(
        low < high and low - 2 <= result.ratings[team] <= high + 2
        for team, (low, high) in intervals.items()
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


def test_cache_serves_answers_without_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cached answers, refusals included, need no key and no request."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    states = team_states(LEAGUE)
    client = DecisionClient("t", cache_dir=tmp_path)
    for first, second, answer in (
        ("Strong", "Weak", {"probabilities": {"a": 0.9, "b": 0.1}}),
        ("Weak", "Strong", {"type": "refusal"}),
    ):
        prompt = instructions(states[first], states[second])
        client.cache[client.cache_key(first, second, prompt)] = {"answer": answer}
    observations = client.ask([("Strong", "Weak")], states)
    assert [obs.probability for obs in observations] == [0.9]
    assert client.refusals == 1


def test_committee_artifacts_load_from_the_repo() -> None:
    """A clean clone carries the committee CSVs the comparison needs."""
    committee = load_committee()
    assert committee[2024, 16]["Oregon"] == 1
    assert len(committee[2026, 15]) == 25
    assert load_playoff_fields()[2024]["Oregon"] == 1
