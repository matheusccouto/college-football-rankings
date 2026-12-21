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
        "A ranking from this season's game results alone. No poll, no team "
        "name, and no credit for last season: the model finds the team "
        "strengths that best explain every score at once, so beating a "
        "strong opponent is worth more than beating a weak one."
    )
    st.write(
        "FCS teams are in the math too, even though only FBS teams are "
        "ranked, because beating a good FCS team is not the same as "
        "beating a bad one. A blowout stops counting past 45 points, home "
        "field is worth 2.5, and every team starts pulled a little toward "
        "average, so one game cannot buy a full-strength rating."
    )
    st.caption(
        f"{artifact['season']} through {artifact['last_game_date']}, "
        f"{artifact['games']} FBS and FCS games. Zero points is an average "
        "FBS team, and the gap between two teams says roughly how far "
        "apart they are. This is a ranking, not a betting line or a win "
        "probability, and it replaced the 2020 iterative algorithm after "
        "the experiments in `research/` beat that algorithm clearly."
    )
    rows = cast("list[dict[str, object]]", artifact["teams"])
    st.dataframe(
        [
            {
                "#": row["rank"],
                "Team": row["team"],
                "Record": row["record"],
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
