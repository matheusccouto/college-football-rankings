"""Tests for the Streamlit application, driven in process."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "college_football_rankings"
    / "app.py"
)


def run_app() -> AppTest:
    """Run the app once and fail here if it raised."""
    at = AppTest.from_file(APP_PATH).run(timeout=30)
    assert not at.exception
    return at


def ranking_table(at: AppTest) -> str:
    """Return the one ranking table on the page."""
    tables = [element.value for element in at.markdown if "<table" in element.value]
    assert len(tables) == 1  # no schedule anymore
    return tables[0]


def test_app_renders_the_committed_ranking() -> None:
    """Year, week, and the ranking columns. Little else."""
    at = run_app()
    assert at.title[0].value == "🏈 College Football Rankings"
    assert [header.value for header in at.header] == ["🏆 Rankings"]
    assert at.selectbox[0].label == "Select year"
    assert at.selectbox[0].options[0] == "2026"
    assert at.selectbox[0].options[-1] == "2010"
    table = ranking_table(at)
    assert "Algorithm" in table
    assert ">AP<" in table
    assert "espncdn.com/i/teamlogos" in table
    assert "Committee" in table  # the latest week has one
    assert ">Pts<" not in table


def test_moving_the_week_slider_moves_the_ranking() -> None:
    """An early week shows the ranking as it stood then, not now."""
    at = run_app()
    latest = ranking_table(at)
    at.select_slider[0].set_value(at.select_slider[0].options[0]).run(timeout=30)
    assert not at.exception
    assert ranking_table(at) != latest


def test_changing_the_year_changes_the_season() -> None:
    """Past seasons run the same graph, with their own AP beside it."""
    at = run_app()
    at.selectbox[0].set_value(2019).run(timeout=30)
    assert not at.exception
    assert "LSU" in ranking_table(at)


def test_committee_appears_only_once_it_has_published() -> None:
    """Early weeks show Algorithm and AP; later weeks add Committee."""
    at = run_app()
    at.select_slider[0].set_value(at.select_slider[0].options[0]).run(timeout=30)
    assert not at.exception
    table = ranking_table(at)
    assert "Committee" not in table
    assert ">AP<" in table
