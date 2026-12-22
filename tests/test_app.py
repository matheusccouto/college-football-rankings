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
    """Year, week, and the ranking columns. Little else."""
    at = AppTest.from_file(APP_PATH).run(timeout=30)
    assert not at.exception
    assert at.title[0].value == "🏈 College Football Rankings"
    assert [header.value for header in at.header] == ["🏆 Rankings"]
    assert at.selectbox[0].label == "Select year"
    assert at.selectbox[0].options[0] == "2026"
    assert at.selectbox[0].options[-1] == "2010"
    tables = [element.value for element in at.markdown if "<table" in element.value]
    assert "Algorithm" in tables[0]
    assert ">AP<" in tables[0]
    assert "espncdn.com/i/teamlogos" in tables[0]
    assert "Committee" in tables[0]  # the latest week has one
    assert ">Pts<" not in tables[0]
    assert len(tables) == 1  # no schedule anymore


def test_moving_the_week_slider_moves_the_ranking() -> None:
    """An early week shows the ranking as it stood then, not now."""
    at = AppTest.from_file(APP_PATH).run(timeout=30)
    latest = at.markdown[1].value
    at.select_slider[0].set_value(at.select_slider[0].options[0]).run(timeout=30)
    assert not at.exception
    assert at.markdown[1].value != latest


def test_changing_the_year_changes_the_season() -> None:
    """Past seasons run the same graph, with their own AP beside it."""
    at = AppTest.from_file(APP_PATH).run(timeout=30)
    at.selectbox[0].set_value(2019).run(timeout=30)
    assert not at.exception
    assert "LSU" in at.markdown[1].value


def test_committee_appears_only_once_it_has_published() -> None:
    """Early weeks show Algorithm and AP; later weeks add Committee."""
    at = AppTest.from_file(APP_PATH).run(timeout=30)
    at.select_slider[0].set_value(at.select_slider[0].options[0]).run(timeout=30)
    assert not at.exception
    tables = [e.value for e in at.markdown if "<table" in e.value]
    assert "Committee" not in tables[0]
    assert ">AP<" in tables[0]
