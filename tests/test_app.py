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
    assert at.title[0].value == "College Football Rankings"
    table = at.dataframe[0].value
    assert len(table) > 100
    assert list(table.columns)[:3] == ["#", "Team", "Record (FBS)"]
    assert table["Power Index"].is_monotonic_decreasing
