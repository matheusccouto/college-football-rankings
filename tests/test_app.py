"""Tests for the Streamlit application, driven in process."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "college_football_rankings"
    / "app.py"
)


def test_app_renders_the_committed_ranking() -> None:
    """The app shows the artifact without any API key in sight."""
    at = AppTest.from_file(APP_PATH).run(timeout=30)
    assert not at.exception
    assert at.title[0].value == "🏈 College Football Rankings"
    assert [header.value for header in at.header] == [
        "🏆 Rankings",
        "📅 Schedule",
    ]
    top = at.dataframe[0].value
    assert len(top) == 25
    assert list(top.columns) == ["#", "Team", "Points"]
    assert top["Points"].is_monotonic_decreasing
    full = at.dataframe[1].value
    assert len(full) > 100
    schedule = at.dataframe[2].value
    assert list(schedule.columns) == ["Opponent", "Ranking", "Score"]
    assert len(schedule) > 0


def test_moving_the_week_slider_moves_the_ranking() -> None:
    """An early week shows the ranking as it stood then, not now."""
    at = AppTest.from_file(APP_PATH).run(timeout=30)
    latest = at.dataframe[0].value.iloc[0]["Team"]
    at.select_slider[0].set_value(at.select_slider[0].options[0]).run(
        timeout=30,
    )
    assert not at.exception
    assert at.dataframe[0].value.iloc[0]["Team"] != latest
    assert len(at.dataframe[2].value) <= 2
