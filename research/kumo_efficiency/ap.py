"""The Associated Press poll as a yardstick, never as an input.

Matheus was explicit about why the poll cannot enter the table: a
solution that waits for the AP to publish is not a solution, and a poll
is a third-party rating besides. What the poll can do is judge us. It
is the human consensus at the same moment our ranking freezes, so
asking who ordered the future better is a fair and humbling question.

The AP ranks 25 teams and says nothing about the rest, so unranked
teams are censored rather than tied for 26th. A game between two ranked
teams has a known AP order, and so does a game between a ranked team
and an unranked one, since the poll did place the ranked team above
everyone it left out. A game between two unranked teams carries no AP
opinion at all, so it leaves the comparison instead of counting as a
tie. The poll gives an order without probabilities, which makes
ordering accuracy the common ground; converting ranks into an invented
log loss would flatter whoever chose the conversion.

Timing matters here. Week 1 of the poll file is the preseason poll,
and the ranks embedded in week ``W`` games match the poll of week
``W``, published before those games kicked off. The poll that reflects
games through week ``W`` is therefore the week ``W + 1`` poll, which
is exactly what a cut after week ``W`` gets compared against.
"""

import csv
import gzip
from typing import TYPE_CHECKING

from research.evaluation import ordering_accuracy

if TYPE_CHECKING:
    from pathlib import Path

    from college_football_rankings.rankings import Game

RANKED = 25


def _team_names(data_dir: Path, season: int) -> dict[str, str]:
    """ESPN team IDs to schedule names, from that season's schedule file."""
    names: dict[str, str] = {}
    path = data_dir / f"cfb_schedules_{season}.csv.gz"
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            names[row["home_id"]] = row["home_team"]
            names[row["away_id"]] = row["away_team"]
    return names


def ap_poll(data_dir: Path, season: int, week: int) -> dict[str, int]:
    """AP ranks published for ``week``, keyed by schedule team name.

    Returns an empty dict when the season file or the week is missing,
    so a cut without a poll is reported as uncovered instead of scored
    against nothing.
    """
    path = data_dir / f"cfb_poll_analytics_{season}.csv"
    if not path.exists():
        return {}
    names = _team_names(data_dir, season)
    ranks: dict[str, int] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["poll"] != "ap" or not row["rank"] or int(row["week"]) != week:
                continue
            team = names.get(row["team_id"])
            if team is not None:
                ranks[team] = int(row["rank"])
    return ranks


def censored_games(games: list[Game], poll: dict[str, int]) -> dict[str, list[Game]]:
    """Split future games by what the poll actually said about them.

    ``both_ranked`` is the hardest and cleanest set, where the AP order
    is a real opinion about two good teams. ``either_ranked`` adds the
    ranked-versus-unranked games, which the poll mostly gets right by
    construction and which therefore say less. Two unranked teams
    appear in neither set.
    """
    return {
        "both_ranked": [
            g for g in games if g.home_team in poll and g.away_team in poll
        ],
        "either_ranked": [
            g for g in games if g.home_team in poll or g.away_team in poll
        ],
    }


def ap_values(poll: dict[str, int], teams: set[str]) -> dict[str, float]:
    """Poll order as higher-is-better values over the teams we rate.

    Unranked teams sit below every ranked one with a shared value. That
    shared value never decides a game, because games between two
    unranked teams are excluded before scoring and a tie in value is
    skipped by ``ordering_accuracy`` anyway.
    """
    return {t: -float(poll.get(t, RANKED + 1)) for t in teams}


def ap_cut(
    games: list[Game],
    poll: dict[str, int],
    methods: dict[str, dict[str, float]],
) -> dict[str, object]:
    """One cut: every method and the AP on the same censored future games."""
    teams = set.intersection(*(set(values) for values in methods.values()))
    rated = [g for g in games if g.home_team in teams and g.away_team in teams]
    groups = censored_games(rated, poll)
    everything = {**methods, "ap": ap_values(poll, teams)}
    overlap = {
        name: len(
            {t for t, _ in sorted(values.items(), key=lambda i: -i[1])[:RANKED]}
            & set(poll)
        )
        for name, values in methods.items()
    }
    return {
        "poll_teams": len(poll),
        "games_after": len(rated),
        "top25_overlap": overlap,
        **{
            f"future_{label}": {
                "n_games": len(group),
                **{name: ordering_accuracy(group, v) for name, v in everything.items()},
            }
            for label, group in groups.items()
        },
    }


def pool_ap(cuts: dict[str, dict[str, object]]) -> dict[str, object]:
    """Pooled ordering accuracy per censored set, counting hits and games."""
    result: dict[str, object] = {}
    for label in ("future_both_ranked", "future_either_ranked"):
        names: set[str] = set()
        for cut in cuts.values():
            group = cut[label]
            if isinstance(group, dict):
                names |= {n for n in group if n != "n_games"}
        pooled: dict[str, object] = {}
        for name in sorted(names):
            hits = games = 0.0
            for cut in cuts.values():
                group = cut[label]
                entry = group.get(name) if isinstance(group, dict) else None
                if isinstance(entry, dict):
                    hits += float(entry["hits"])
                    games += float(entry["n"])
            pooled[name] = (
                {"n": games, "hits": hits, "accuracy": hits / games} if games else None
            )
        result[label] = pooled
    return result
