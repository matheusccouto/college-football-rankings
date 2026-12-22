"""Streamlit app: read the committed artifact, call nothing.

The page is deliberately small: pick a year and a week, and compare
the algorithm with the AP top 25, plus the playoff committee in the
weeks it has published one. No points and no schedule, because a
ranking is an order. Underneath is one ridge regression over every
FBS and FCS game, read from a committed artifact with a snapshot per
week and season, so the page needs no API key and moving a selector
recomputes nothing. AP and committee are yardsticks beside the
ranking, never inputs to it.
"""

import html
import json
from pathlib import Path
from typing import cast

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
TOP = 25
LOGO = "https://a.espncdn.com/i/teamlogos/ncaa/500/{}.png"

STYLE = """
<style>
table.ranking {width: 100%; border-collapse: collapse; font-size: 0.95rem;}
table.ranking th {text-align: left; font-weight: 600; padding: 0.45rem 0.6rem;
  border: none; border-bottom: 2px solid rgba(128,128,128,0.35);}
table.ranking td {padding: 0.38rem 0.6rem; vertical-align: middle;
  border: none; border-bottom: 1px solid rgba(128,128,128,0.18);}
table.ranking td.rank {width: 2.2rem; color: gray;}
table.ranking img {height: 22px; width: 22px; object-fit: contain;
  vertical-align: -6px; margin-right: 0.45rem;}
table.ranking .record {color: gray; font-size: 0.85em; margin-left: 0.35rem;}
@media (max-width: 640px) {
  table.ranking {font-size: 0.8rem;}
  table.ranking td, table.ranking th {padding: 0.3rem 0.22rem;}
  table.ranking td.rank {width: 1.4rem;}
  table.ranking img {height: 16px; width: 16px; margin-right: 0.22rem;}
  table.ranking .record {display: none;}
}
</style>
"""


def _team(name: str, record: str, logos: dict[str, str]) -> str:
    """Logo, name and record as one table cell."""
    logo = LOGO.format(logos[name]) if name in logos else ""
    image = f'<img src="{logo}" alt="">' if logo else ""
    return (
        f'{image}{html.escape(name)}<span class="record">{html.escape(record)}</span>'
    )


def _comparison(
    teams: list[list[object]],
    yardsticks: list[tuple[str, list[str]]],
    logos: dict[str, str],
) -> str:
    """Algorithm beside each yardstick that exists this week."""
    by_team = {str(row[0]): row for row in teams}
    rows = []
    for rank in range(TOP):
        team, record = teams[rank]
        cells = [f"<td>{_team(str(team), str(record), logos)}</td>"]
        for _, ranked in yardsticks:
            name = ranked[rank] if rank < len(ranked) else ""
            record = str(by_team[name][1]) if name in by_team else ""
            cells.append(f"<td>{_team(name, record, logos) if name else ''}</td>")
        rows.append(f'<tr><td class="rank">{rank + 1}</td>' + "".join(cells) + "</tr>")
    heads = "".join(f"<th>{name}</th>" for name, _ in yardsticks)
    return (
        f'<table class="ranking"><tr><th></th><th>Algorithm</th>{heads}</tr>'
        f"{''.join(rows)}</table>"
    )


def main() -> None:
    """Render the selectors and the ranking. That is the whole page."""
    st.set_page_config(
        page_title="College Football Rankings",
        page_icon=str(ROOT / "img" / "favicon.png"),
    )
    artifact = cast(
        "dict[str, object]",
        json.loads((ROOT / "artifacts" / "ranking.json").read_text()),
    )
    seasons = cast("list[dict[str, object]]", artifact["seasons"])

    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("🏈 College Football Rankings")

    left, right = st.columns([1, 3])
    years = [int(cast("int", season["season"])) for season in seasons]
    year = left.selectbox("Select year", years)
    season = seasons[years.index(year)]
    weeks = cast("list[dict[str, object]]", season["weeks"])
    labels = [str(week["label"]) for week in weeks]
    label = right.select_slider("Select week", options=labels, value=labels[-1])
    index = labels.index(label)
    week = weeks[index]
    teams = cast("list[list[object]]", week["teams"])
    committee = cast("list[str]", week["committee"])
    ap = cast("list[str]", week["ap"])
    logos = cast("dict[str, str]", season["logos"])
    yardsticks = [("Committee", committee), ("AP", ap)] if committee else [("AP", ap)]

    st.header("🏆 Rankings")
    st.markdown(_comparison(teams, yardsticks, logos), unsafe_allow_html=True)
    st.caption("Results only. Committee and AP shown for comparison.")


if __name__ == "__main__":
    main()
