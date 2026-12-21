"""Aggregate raw ESPN plays into one line per game and side.

The source files carry hundreds of columns, including betting spreads
and ready-made EPA, so this loader reads an explicit allowlist of raw
columns and nothing else. A test checks the allowlist against the
negative list below, because selecting by prefix would eventually let a
modeled column through. Success, explosiveness, garbage time and
finishing are computed here from downs, distances and yardage, with the
definitions in the code where anyone can argue with them.

Pandas and pyarrow are not project dependencies, so this runs in the same
own environment as ``kumo.py`` (``pip install structured-data-models
pandas pyarrow``, Python 3.14) and writes small CSVs beside the parquet
files. The model itself only reads those CSVs with the standard library.
"""

import argparse
import csv
import importlib
import sys
from pathlib import Path
from typing import Any

# Raw facts about a play. Team IDs appear only to tell home from away and
# never leave this module.
COLUMNS = (
    "game_id",
    "pos_team_id",
    "homeTeamId",
    "period",
    "down",
    "distance",
    "statYardage",
    "scrimmage_play",
    "rush",
    "pass",
    "sack",
    "int",
    "fumble_lost",
    "TFL",
    "td_play",
    "start.yardsToEndzone",
    "pos_score_diff_start",
    "drive.id",
    "drive.result",
)
# Anything modeled, priced or ranked by somebody else. The test keeps
# COLUMNS clean of every one of these substrings.
FORBIDDEN = (
    "epa",
    "wpa",
    "wp_",
    "ppa",
    "spread",
    "overunder",
    "favorite",
    "garbage",
    "havoc",
    "line_yards",
    "success",
    "explosive",
    "rating",
    "rank",
    "prob",
    "recommendation",
)

# Our garbage time, declared rather than borrowed: a lead this big in
# this quarter means backups and clock-killing, and those plays say more
# about the score than about the teams.
GARBAGE_LEAD = {2: 38, 3: 28, 4: 22}
SUCCESS_FRACTION = {1: 0.5, 2: 0.7, 3: 1.0, 4: 1.0}
EXPLOSIVE_RUSH = 12
EXPLOSIVE_PASS = 16
REDZONE = 20
MIN_SCRIMMAGE_PLAYS = 80  # below this the file has a partial game
# The label changed in 2014, the football did not.
DRIVE_POINTS = {
    "TD": 7.0,
    "RUSHING TD": 7.0,
    "PASSING TD": 7.0,
    "FG": 3.0,
    "FG GOOD": 3.0,
    "SF": -2.0,
    "SAFETY": -2.0,
}

FIELDS = (
    "plays",
    "successes",
    "explosives",
    "play_yards",
    "rushes",
    "rush_successes",
    "dropbacks",
    "pass_successes",
    "sacks",
    "stuffs",
    "tfls",
    "ints",
    "fumbles",
    "all_plays",
    "all_successes",
    "all_yards",
    "drives",
    "start_yards",
    "drive_points",
    "redzone_trips",
    "redzone_points",
)


def _garbage(period: int, score_diff: float) -> bool:
    lead = GARBAGE_LEAD.get(min(period, 4))
    return lead is not None and abs(score_diff) > lead


def _success(play: dict[str, Any]) -> bool:
    """50/70/100 success, with a touchdown successful by definition."""
    if play["td_play"]:
        return True
    fraction = SUCCESS_FRACTION.get(int(play["down"]))
    if fraction is None:
        return False
    return float(play["statYardage"]) >= fraction * float(play["distance"] or 0)


def aggregate(plays: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, float]]:
    """Sum one season's scrimmage plays by game and side.

    A game with too few scrimmage plays is a partial file, not a quiet
    afternoon, so it drops out entirely and the box score carries that
    game alone. Drive points count a touchdown as seven and a field goal
    as three, which is rough about extra points and honest about what
    finishing a drive is worth.
    """
    scrimmage: dict[str, list[dict[str, Any]]] = {}
    for play in plays:
        if play["scrimmage_play"] and int(play["down"]) in SUCCESS_FRACTION:
            scrimmage.setdefault(str(int(play["game_id"])), []).append(play)
    result: dict[tuple[str, str], dict[str, float]] = {}
    for game_id, game in scrimmage.items():
        if len(game) < MIN_SCRIMMAGE_PLAYS:
            continue
        drives: dict[str, list[dict[str, Any]]] = {}
        for play in game:
            side = "home" if play["pos_team_id"] == play["homeTeamId"] else "away"
            sums = result.setdefault((game_id, side), dict.fromkeys(FIELDS, 0.0))
            yards = float(play["statYardage"])
            success = _success(play)
            sums["all_plays"] += 1
            sums["all_successes"] += success
            sums["all_yards"] += yards
            drives.setdefault(str(play["drive.id"]), []).append(play)
            if _garbage(int(play["period"]), float(play["pos_score_diff_start"])):
                continue
            sums["plays"] += 1
            sums["successes"] += success
            sums["play_yards"] += yards
            sums["explosives"] += (bool(play["rush"]) and yards >= EXPLOSIVE_RUSH) or (
                bool(play["pass"]) and yards >= EXPLOSIVE_PASS
            )
            sums["rushes"] += bool(play["rush"])
            sums["rush_successes"] += bool(play["rush"]) and success
            sums["stuffs"] += bool(play["rush"]) and yards <= 0
            sums["dropbacks"] += bool(play["pass"])
            sums["pass_successes"] += bool(play["pass"]) and success
            sums["sacks"] += bool(play["sack"])
            sums["tfls"] += bool(play["TFL"])
            sums["ints"] += bool(play["int"])
            sums["fumbles"] += bool(play["fumble_lost"])
        for drive in drives.values():
            first = drive[0]
            if _garbage(int(first["period"]), float(first["pos_score_diff_start"])):
                continue
            side = "home" if first["pos_team_id"] == first["homeTeamId"] else "away"
            sums = result.setdefault((game_id, side), dict.fromkeys(FIELDS, 0.0))
            points = DRIVE_POINTS.get(str(first["drive.result"]), 0.0)
            sums["drives"] += 1
            sums["start_yards"] += float(first["start.yardsToEndzone"])
            sums["drive_points"] += points
            if min(float(p["start.yardsToEndzone"]) for p in drive) <= REDZONE:
                sums["redzone_trips"] += 1
                sums["redzone_points"] += points
    return {key: sums for key, sums in result.items() if sums["plays"]}


def write_season(data_dir: Path, season: int) -> Path:
    """Read one parquet's allowlisted columns and write the aggregate CSV."""
    pandas = importlib.import_module("pandas")
    source = data_dir / "pbp" / f"play_by_play_{season}.parquet"
    frame = pandas.read_parquet(source, columns=list(COLUMNS))
    sums = aggregate(frame.to_dict("records"))
    out = data_dir / "pbp" / f"team_game_{season}.csv"
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["game_id", "home_away", *FIELDS])
        for (game_id, side), values in sorted(sums.items()):
            writer.writerow([game_id, side, *[values[field] for field in FIELDS]])
    sys.stdout.write(f"{season}: {len(sums) // 2} games -> {out}\n")
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: aggregate every season the round may use."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seasons", default="2008-2023")
    args = parser.parse_args(argv)
    first, _, last = args.seasons.partition("-")
    for season in range(int(first), int(last or first) + 1):
        write_season(args.data_dir, season)


if __name__ == "__main__":
    main()
