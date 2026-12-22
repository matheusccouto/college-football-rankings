"""Streamlit app: read the committed artifact, call nothing.

The page keeps the shape of the original one: pick a year and a week,
compare the algorithm with the AP top 25, then look at a team's
schedule, logos included. What changed underneath is the model, one
ridge regression over every FBS and FCS game instead of the 2020
iterative algorithm, and where the numbers come from: a committed
artifact with a snapshot per week and season, so the page needs no
API key and moving a selector recomputes nothing. The AP poll is a
yardstick beside the ranking, never an input to it.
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
table.ranking td.points {width: 4.5rem; text-align: right; color: gray;}
table.ranking img {height: 22px; width: 22px; object-fit: contain;
  vertical-align: -6px; margin-right: 0.45rem;}
table.ranking .record {color: gray; font-size: 0.85em; margin-left: 0.35rem;}
@media (max-width: 640px) {
  table.ranking {font-size: 0.88rem;}
  table.ranking td, table.ranking th {padding: 0.32rem 0.35rem;}
  table.ranking img {height: 18px; width: 18px; margin-right: 0.3rem;}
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


def _comparison(teams: list[list[object]], ap: list[str], logos: dict[str, str]) -> str:
    """Algorithm and AP, side by side, as the old page had them."""
    by_team = {str(row[0]): row for row in teams}
    rows = []
    for rank in range(TOP):
        team, record, points = teams[rank]
        ap_team = ap[rank] if rank < len(ap) else ""
        ap_record = str(by_team[ap_team][1]) if ap_team in by_team else ""
        ap_cell = _team(ap_team, ap_record, logos) if ap_team else ""
        rows.append(
            f'<tr><td class="rank">{rank + 1}</td>'
            f"<td>{_team(str(team), str(record), logos)}</td>"
            f'<td class="points">{float(cast("float", points)):.1f}</td>'
            f"<td>{ap_cell}</td></tr>"
        )
    return (
        '<table class="ranking"><tr><th></th><th>Algorithm</th>'
        f"<th>Pts</th><th>AP</th></tr>{''.join(rows)}</table>"
    )


def _schedule(
    games: list[list[object]],
    teams: list[list[object]],
    logos: dict[str, str],
) -> str:
    """One team's games, with the opponent's current rank."""
    rank = {str(row[0]): index + 1 for index, row in enumerate(teams)}
    record = {str(row[0]): str(row[1]) for row in teams}
    rows = []
    for _, opponent, score in games:
        name = str(opponent)
        place = f"#{rank[name]}" if name in rank else ""
        rows.append(
            f"<tr><td>{_team(name, record.get(name, ''), logos)}</td>"
            f'<td class="rank">{place}</td><td>{html.escape(str(score))}</td></tr>'
        )
    return (
        '<table class="ranking"><tr><th>Opponent</th><th></th>'
        f"<th>Score</th></tr>{''.join(rows)}</table>"
    )


def main() -> None:
    """Render the ranking, the selectors and the schedule."""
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
    ap = cast("list[str]", week["ap"])
    logos = cast("dict[str, str]", season["logos"])
    schedules = cast("dict[str, list[list[object]]]", season["schedules"])

    st.header("🏆 Rankings")
    st.markdown(_comparison(teams, ap, logos), unsafe_allow_html=True)

    st.header("📅 Schedule")
    options = sorted(schedules)
    team = st.selectbox(
        "Select team",
        options,
        index=options.index(str(teams[0][0])),
    )
    games = [game for game in schedules[team] if int(cast("int", game[0])) <= index]
    st.markdown(_schedule(games, teams, logos), unsafe_allow_html=True)
    st.caption("Results only. AP shown for comparison.")


if __name__ == "__main__":
    main()
