"""The methods the experiments measure themselves against.

``power`` is the 2020 iterative algorithm that used to be the product.
The graph beat it and took the page, but the history stays here, verbatim,
because every committed number in this folder was scored against it.
"""

from college_football_rankings.rankings import (
    Game,
    games_by_team,
)

TOLERANCE = 1e-6


def power(games: list[Game], *, consider_margin: bool = False) -> dict[str, float]:
    """Iterate the 2020 algorithm to equilibrium, power in 0-1.

    Beating a strong opponent earns more than beating a weak one, and
    losing to a weak one costs more. Everyone starts at 0.5; the 2020
    version started random, and the equilibrium does not care.
    """
    by_team = games_by_team(games)
    current = dict.fromkeys(by_team, 0.5)
    for _ in range(1000):
        future = {}
        for team, schedule in by_team.items():
            total = 0.0
            for game in schedule:
                margin = float(game.margin_for(team))
                if not consider_margin:
                    margin = max(-1.0, min(1.0, margin))
                opponent = current[game.opponent_of(team)]
                total += (opponent if margin > 0 else 1 - opponent) * margin
            future[team] = total
        low, high = min(future.values()), max(future.values())
        future = (
            dict.fromkeys(future, 0.5)
            if high == low
            else {t: (v - low) / (high - low) for t, v in future.items()}
        )
        moved = max(abs(future[t] - current[t]) for t in current)
        current = future
        if moved < TOLERANCE:
            return current
    msg = "not enough games played to find equilibrium"
    raise RuntimeError(msg)


def average_margin(games: list[Game]) -> dict[str, float]:
    """Return the dumb baseline: mean margin, no schedule credit."""
    return {
        team: sum(g.margin_for(team) for g in schedule) / len(schedule)
        for team, schedule in games_by_team(games).items()
    }
