"""Streamlit app: read the committed artifact, call nothing."""

import json
from pathlib import Path
from typing import cast

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Render the ranking."""
    st.set_page_config(page_title="College Football Rankings", page_icon="🏈")
    artifact = cast(
        "dict[str, object]",
        json.loads((ROOT / "artifacts" / "ranking.json").read_text()),
    )
    st.title("College Football Rankings")
    st.write(
        "An unbiased ranker from 2020. No poll, rating or team name enters: "
        "the algorithm iterates game results to equilibrium, where beating "
        "a strong opponent earns more than beating a weak one."
    )
    st.caption(
        f"{artifact['season']} through {artifact['last_game_date']}, "
        f"{artifact['games']} FBS vs FBS games. Points are expected margin "
        "against an average FBS team on a neutral field, so the gap between "
        "two teams is their neutral-field spread. Records count FBS games "
        "alone. Attempts to beat this algorithm live in `research/`; so far "
        "none has."
    )
    rows = cast("list[dict[str, object]]", artifact["teams"])
    st.dataframe(
        [
            {
                "#": row["rank"],
                "Team": row["team"],
                "Record (FBS)": row["record"],
                "Points": row["points"],
            }
            for row in rows
        ],
        hide_index=True,
        width="stretch",
        height=700,
    )


if __name__ == "__main__":
    main()
