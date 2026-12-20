"""Build one ranking: waves of pairs, refitting between waves.

Random rounds come first and stay in the graph as long-distance anchors.
Swiss rounds follow, pairing teams the current fit thinks are close, where
an answer carries the most information. Nothing seeds the graph: no
third-party rating, and not the old iterative algorithm either.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

from college_football_rankings.data import Game, teams_in
from college_football_rankings.decisions import (
    DEFAULT_CACHE_DIR,
    DecisionClient,
    team_states,
)
from college_football_rankings.probit import (
    Fit,
    Observation,
    Pair,
    fit,
    random_matching,
    swiss_matching,
)


@dataclass(frozen=True)
class Ranking:
    """A fitted ranking with everything needed to audit it."""

    model: str
    cutoff: str
    teams: list[str]
    fit: Fit
    observations: list[Observation]
    waves: list[int]
    requests: int
    prompt_tokens: int
    cost: float
    refusals: int
    seconds: float


@dataclass(frozen=True)
class GraphConfig:
    """Shape of the comparison graph."""

    random_rounds: int = 6
    swiss_waves: tuple[int, ...] = (3, 3)
    seed: int = 2026
    named: bool = False
    cache_dir: Path = field(default_factory=lambda: DEFAULT_CACHE_DIR)

    @property
    def degree(self) -> int:
        """Comparisons per team when every round matches everyone."""
        return self.random_rounds + sum(self.swiss_waves)


def rank(
    games: list[Game],
    model: str,
    cutoff: str,
    config: GraphConfig | None = None,
) -> Ranking:
    """Rank every team in ``games`` with one decision model."""
    config = config or GraphConfig()
    teams = teams_in(games)
    states = team_states(games, named=config.named)
    client = DecisionClient(model=model, cutoff=cutoff, cache_dir=config.cache_dir)
    rnd = np.random.default_rng(config.seed)
    used: set[Pair] = set()
    observations: list[Observation] = []
    waves: list[int] = []

    def play(rounds: list[list[Pair]]) -> None:
        pairs = [pair for one_round in rounds for pair in one_round]
        used.update(pairs)
        observations.extend(client.ask(pairs, states))
        waves.append(len(pairs))

    rounds: list[list[Pair]] = []
    pending: set[Pair] = set()
    for _ in range(config.random_rounds):
        one_round = random_matching(teams, used | pending, rnd)
        pending.update(one_round)
        rounds.append(one_round)
    play(rounds)

    for wave_size in config.swiss_waves:
        ratings = fit(teams, observations).ratings
        rounds = []
        pending = set()
        for _ in range(wave_size):
            one_round = swiss_matching(ratings, used | pending, rnd)
            pending.update(one_round)
            rounds.append(one_round)
        play(rounds)

    return Ranking(
        model=model,
        cutoff=cutoff,
        teams=teams,
        fit=fit(teams, observations),
        observations=observations,
        waves=waves,
        requests=client.requests,
        prompt_tokens=client.prompt_tokens,
        cost=client.cost,
        refusals=client.refusals,
        seconds=client.seconds,
    )
