"""Streamlit app: read the committed artifact, call nothing.

The page keeps the shape of the original one: pick a week, see the
top 25, then look at a team's schedule. What changed underneath is
the model, one ridge regression over every FBS and FCS game instead
of the 2020 iterative algorithm, and where the numbers come from: a
committed artifact with a snapshot per week, so the page needs no
API key and moving the slider recomputes nothing.
"""

import json
from pathlib import Path
from typing import cast

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
TOP = 25


def _rows(teams: list[dict[str, object]]) -> list[dict[str, object]]:
    """Ranking rows as the table shows them."""
    return [
        {
            "#": row["rank"],
            "Team": f"{row['team']} {row['record']}",
            "Points": row["points"],
        }
        for row in teams
    ]


def main() -> None:
    """Render the ranking, the week selector and the schedule."""
    st.set_page_config(
        page_title="College Football Rankings",
        page_icon=str(ROOT / "img" / "favicon.png"),
    )
    artifact = cast(
        "dict[str, object]",
        json.loads((ROOT / "artifacts" / "ranking.json").read_text()),
    )
    weeks = cast("list[dict[str, object]]", artifact["weeks"])
    schedules = cast(
        "dict[str, list[dict[str, object]]]",
        artifact["schedules"],
    )

    st.title("🏈 College Football Rankings")
    st.write(
        "A ranking from this season's game results alone. No poll, no "
        "team name, and no credit for last season: the model finds the "
        "team strengths that best explain every score at once, so "
        "beating a strong opponent is worth more than beating a weak "
        "one. FCS teams are in the math too, even though only FBS "
        "teams are ranked."
    )
    st.caption(
        f"{artifact['season']} through {artifact['last_game_date']}, "
        f"{artifact['games']} FBS and FCS games. Zero points is an "
        "average FBS team, and the gap between two teams says roughly "
        "how far apart they are. This is a ranking, not a betting line "
        "or a win probability."
    )

    labels = [str(week["label"]) for week in weeks]
    label = st.select_slider(
        "Select week",
        options=labels,
        value=labels[-1],
    )
    index = labels.index(label)
    teams = cast("list[dict[str, object]]", weeks[index]["teams"])
    by_team = {str(row["team"]): row for row in teams}

    st.sidebar.title("Algorithm Settings")
    st.sidebar.write(
        "Margin always counts, capped at 45 points, home field is "
        "worth 2.5, and FCS teams start 26 points below average. "
        "The old switches are gone: the graph has no win-probability "
        "mode to turn on, and a ranking that ignored margin would "
        "just be a worse ranking."
    )

    st.header("🏆 Rankings")
    st.dataframe(
        _rows(teams[:TOP]),
        hide_index=True,
        width="stretch",
    )
    with st.expander("Full ranking"):
        st.dataframe(_rows(teams), hide_index=True, width="stretch")

    st.header("📅 Schedule")
    team = st.selectbox(
        "Select team",
        options=sorted(schedules),
        index=sorted(schedules).index(str(teams[0]["team"])),
    )
    rows = []
    for game in schedules[team]:
        if int(cast("int", game["week"])) > index:
            continue
        opponent = str(game["opponent"])
        known = by_team.get(opponent)
        rows.append(
            {
                "Opponent": (
                    f"{opponent} {known['record']}" if known is not None else opponent
                ),
                "Ranking": f"#{known['rank']}" if known is not None else "",
                "Score": game["score"],
            },
        )
    st.dataframe(rows, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
