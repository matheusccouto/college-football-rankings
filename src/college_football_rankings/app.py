"""Streamlit app: read the committed artifact, call nothing.

Ranking generation lives in ``college_football_rankings.generate``. A page
load here costs zero tokens, which also means the app works with no secrets
at all.
"""

import json
from pathlib import Path
from typing import cast

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RANKING_PATH = ROOT / "artifacts" / "ranking.json"
BACKTEST_PATH = ROOT / "artifacts" / "backtest.json"
COMMITTEE_PATH = ROOT / "artifacts" / "committee.json"
LABELS = {
    "google/gemini-decision-2": "Gemini Decision 2",
    "decision": "Decision model",
    "iterative_margin": "Iterative (margin)",
    "iterative_no_margin": "Iterative (win/loss)",
    "average_margin": "Average margin",
}


def _load(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_text()))


def _ranking_table(model: dict[str, object]) -> list[dict[str, object]]:
    rows = cast("list[dict[str, object]]", model["teams"])
    return [
        {
            "#": row["rank"],
            "Team": row["team"],
            "Record": row["record"],
            "Power Index": row["power_index"],
            "80% interval": " to ".join(
                f"{value:+.1f}" for value in cast("list[float]", row["interval_80"])
            ),
            "Win % vs average": round(
                100 * cast("float", row["win_prob_vs_average"]),
                1,
            ),
            "Iterative #": row["iterative_rank"],
        }
        for row in rows
    ]


def _diagnostics(model: dict[str, object]) -> None:
    gamma = cast("float", model["gamma"])
    inconsistency = cast("float", model["order_inconsistency"])
    residual = cast("float", model["residual_mae"])
    columns = st.columns(4)
    columns[0].metric("Pairs asked, both orders", str(model["pairs"]))
    columns[1].metric("Position bias (points)", f"{gamma:+.2f}")
    columns[2].metric("Order inconsistency", f"{inconsistency:.3f}")
    columns[3].metric("Intransitivity (MAE)", f"{residual:.3f}")
    st.caption(
        "Position bias is what listing a team first was worth, fitted "
        "jointly and removed from the ratings. Order inconsistency is the "
        "mean |p(AB) + p(BA) - 1|. Intransitivity is how far the raw "
        "answers sit from any one-dimensional rating, which is a finding "
        "about the judge rather than an error to hide.",
    )


def _backtest() -> None:
    if not BACKTEST_PATH.exists():
        return
    artifact = _load(BACKTEST_PATH)
    aggregates = cast("dict[str, dict[str, object]]", artifact["aggregates"])
    st.header("Does it predict anything?")
    st.write(
        "Rankings frozen after weeks 8 and 12 of 2024 and 2025, scored on "
        "every FBS game played after each cutoff. Lower log loss is better. "
        "Pooled counts cover a game once per cutoff that precedes it.",
    )
    rows = []
    for aggregate in aggregates.values():
        metrics = cast("dict[str, dict[str, float]]", aggregate["metrics"])
        rows.extend(
            {
                "Method": LABELS.get(method, method),
                "Games": int(values["n"]),
                "Log loss": round(values["log_loss"], 4),
                "Brier": round(values["brier"], 4),
                "Accuracy": round(values["accuracy"], 3),
                "Margin MAE": round(values["margin_mae"], 2),
            }
            for method, values in metrics.items()
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(str(artifact["note"]))


def _committee() -> None:
    if not COMMITTEE_PATH.exists():
        return
    artifact = _load(COMMITTEE_PATH)
    st.header("What about the selection committee?")
    st.write(
        "The committee is not ground truth. It ranks resume and "
        "deservingness, this index ranks predictive strength, and "
        "disagreeing with it is not an error by definition. Each ranking "
        "below was frozen the day before a specific committee release. "
        "The future columns ask the separate question: in games played "
        "after the release, how often did the better-ranked team win?"
    )
    cuts = cast("list[dict[str, object]]", artifact["cuts"])
    rows = []
    for cut in cuts:
        both = cast("dict[str, dict[str, float]]", cut["future_both_ranked"])
        either = cast("dict[str, dict[str, float]]", cut["future_either_ranked"])
        rows.append(
            {
                "Season": cut["season"],
                "Games through week": cut["games_through_week"],
                "Top 25 overlap": f"{cut['top25_overlap']}/25",
                "Rank correlation": round(
                    cast("float", cut["rank_correlation_ranked"]), 2
                ),
                "Mean displacement": round(cast("float", cut["mean_displacement"]), 1),
                "Future, both ranked (us / committee / iterative)": " / ".join(
                    f"{both[name]['accuracy']:.2f}"
                    for name in ("decision", "committee", "iterative_margin")
                )
                + f"  (n={int(both['decision']['n'])})",
                "Future, either ranked": " / ".join(
                    f"{either[name]['accuracy']:.2f}"
                    for name in ("decision", "committee", "iterative_margin")
                )
                + f"  (n={int(either['decision']['n'])})",
            },
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(str(artifact["note"]))


def main() -> None:
    """Render the ranking."""
    st.set_page_config(page_title="College Football Rankings", page_icon="🏈")
    artifact = _load(RANKING_PATH)

    st.title("College Football Rankings")
    st.write(
        "An unbiased ranker. Gemini Decision 2 compares anonymous teams two "
        "at a time, seeing only game logs and raw opponent context: no "
        "names, no conferences, no polls, no betting lines. Math then does "
        "the bookkeeping and turns those win probabilities into ratings in "
        "points.",
    )
    model = artifact
    st.caption(
        f"{artifact['season']} season through {artifact['last_game_date']}, "
        f"{artifact['games']} FBS vs FBS games. Power Index is expected "
        "points against an average FBS team on a neutral field, so the gap "
        "between two teams is their neutral-field spread. The iterative "
        "column is the original 2020 algorithm, kept as a cheap comparison.",
    )
    st.dataframe(_ranking_table(model), hide_index=True, width="stretch", height=700)
    _diagnostics(model)
    _backtest()
    _committee()

    with st.expander("How the ranking works, and where it stops"):
        st.write(
            "Each question asks who would win tomorrow on a neutral field. "
            "Random rounds open the comparison graph and stay as "
            "long-distance anchors; Swiss rounds then pair teams the current "
            "fit thinks are close. A probit fit (Thurstone-Mosteller) with "
            "sigma 15.5 points, the empirical spread of college football "
            "margins, turns answers into ratings. Intervals come from "
            "resampling pairs.\n\n"
            "Limits: anonymous means no talent or reputation prior, which "
            "hurts early in a season; strength is one number, so matchup "
            "effects vanish; sigma is fixed for everyone; and opponent "
            "context is raw on purpose, since adjusting it first would let "
            "an algorithm decide before the model looks.",
        )


if __name__ == "__main__":
    main()
