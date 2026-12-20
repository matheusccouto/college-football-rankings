"""The original iterative algorithm, kept as a baseline.

Semantics match the 2020 version: start from random power values, then
repeat a round where beating a strong opponent earns more than beating a
weak one and losing to a weak opponent costs more than losing to a strong
one, renormalizing to 0-1 each round until the values stop moving. The old
post-game win probability option is gone, since the current data boundary
does not carry that field.
"""

import numpy as np

from college_football_rankings.data import Game, games_by_team

# The 2020 budget was 100 rounds, which the margin variant misses at
# midseason cutoffs (it needs about 130). Same equilibrium, more patience.
MAX_ROUNDS = 1000
TOLERANCE = 1e-6


class EquilibriumError(Exception):
    """No equilibrium within the round budget."""


def _normalize(values: dict[str, float]) -> dict[str, float]:
    low, high = min(values.values()), max(values.values())
    if high == low:
        return dict.fromkeys(values, 0.5)
    return {team: (value - low) / (high - low) for team, value in values.items()}


def power(
    games: list[Game],
    *,
    consider_margin: bool = False,
    random_state: int | None = None,
) -> dict[str, float]:
    """Return iterative power in 0-1 for every team in ``games``."""
    by_team = games_by_team(games)
    rnd = np.random.default_rng(random_state)
    current = {team: 0.4 + float(rnd.random()) / 10 for team in by_team}

    for _ in range(MAX_ROUNDS):
        future: dict[str, float] = {}
        for team, schedule in by_team.items():
            total = 0.0
            for game in schedule:
                margin = float(game.margin_for(team))
                if not consider_margin:
                    margin = max(-1.0, min(1.0, margin))
                opponent_power = current[game.opponent_of(team)]
                if margin > 0:
                    total += opponent_power * margin
                else:
                    total += (1 - opponent_power) * margin
            future[team] = total
        future = _normalize(future)
        moved = max(abs(future[team] - current[team]) for team in current)
        current = future
        if moved < TOLERANCE:
            return current
    msg = "not enough games played to find equilibrium"
    raise EquilibriumError(msg)


def average_margin(games: list[Game]) -> dict[str, float]:
    """Return the dumb baseline: mean point margin per game, no schedule credit."""
    return {
        team: sum(game.margin_for(team) for game in schedule) / len(schedule)
        for team, schedule in games_by_team(games).items()
    }
