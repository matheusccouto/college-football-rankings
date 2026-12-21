"""Run the frozen Kumo design, its controls, the ceiling and the AP check.

Development selected the design, so this module holds it as a constant
and offers no knob that could quietly reselect on confirmation. The
only choice at the command line is which split to score, and
confirmation was run once, after development finished.

The frozen table gives Kumo both teams side by side rather than their
difference, because the model did measurably better when it could see
levels as well as gaps. Thirty-one raw state features per team cover
score, box efficiency, play-by-play success and explosiveness we
computed ourselves, opponent context three hops out with direct games
excluded, and FCS games kept apart. Context stops at 5,000 evenly
spaced rows, which local CPU memory requires and which screens showed
costs nothing against the full context, and the ridge control sees the
identical rows so the comparison stays about the estimator.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from research.kumo_efficiency.ap import ap_cut, ap_poll, pool_ap
from research.kumo_efficiency.evaluate import (
    CONFIRMATION,
    DEVELOPMENT,
    Method,
    compare,
    design_method,
    graph_method,
    summarize,
)
from research.kumo_efficiency.kumo import Kumo
from research.kumo_efficiency.model import (
    BOX,
    CONTEXT,
    FCS,
    HOP2,
    PBP,
    PBP_CONTEXT,
    SCORE,
    Data,
    Design,
    Table,
    ratings_from_margins,
    ridge_predict,
    table,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from research.kumo_efficiency.evaluate import Ratings

HERE = Path(__file__).parent

LEAN = (
    "games",
    "win_pct",
    "margin",
    "success_for",
    "success_against",
    "explosive_for",
    "explosive_against",
    "pbp_ypp_for",
    "pbp_ypp_against",
    "turnovers_for",
    "turnovers_against",
    "opp_margin",
    "opp_win_pct",
    "opp_success_for",
    "opp_success_against",
    "hop2_margin",
    "fcs_games",
    "fcs_margin",
    "ypp_for",
    "ypp_against",
    "opp_ypp_for",
    "opp_ypp_against",
    "hop2_success_for",
    "hop2_success_against",
    "hop2_ypp_for",
    "hop2_ypp_against",
    "hop3_margin",
    "points_for",
    "points_against",
    "third_for",
    "third_against",
)
FROZEN = Design(
    "leanboth",
    LEAN,
    first_training=2008,
    regular_only=True,
    include_next=True,
    cap=28,
    max_rows=5000,
    representation="both",
    rounds=64,
)
_KEY = (
    "margin",
    "win_pct",
    "ypp_for",
    "ypp_against",
    "success_for",
    "success_against",
    "pbp_ypp_for",
    "pbp_ypp_against",
)
_BASE = (
    SCORE
    + BOX
    + tuple(f"opp_{x}" for x in CONTEXT)
    + tuple(f"hop2_{x}" for x in HOP2)
    + FCS
    + PBP
    + tuple(f"opp_{x}" for x in PBP_CONTEXT)
)
DEEP_FEATURES = _BASE + tuple(
    name
    for name in (f"{p}_{x}" for p in ("hop2", "hop3") for x in _KEY)
    if name not in _BASE
)
# The best honest ridge from development, and the table the ceiling uses.
# Ridge liked this wider table and every row, where Kumo wanted fewer of
# both, which is itself one of the round's findings. Wider is not
# everything: the extra box and play-by-play families and recent form
# (BOX_EXTRA, PBP_EXTRA, FORM) lost in screens and never joined it.
DEEP = Design(
    "deep",
    DEEP_FEATURES,
    first_training=2008,
    regular_only=True,
    include_next=True,
    cap=28,
)
RIDGE_LAM = 500.0
CEILING_LAM = 500.0


def _ridge(lam: float) -> Callable[[Design, int, int, Table], np.ndarray]:
    def predict(_d: Design, _s: int, _w: int, built: Table) -> np.ndarray:
        return ridge_predict(built, lam)

    return predict


def ceiling_method(data: Data, graph: Method) -> Method:
    """Graph spread plus a ridge on raw efficiency, as a labeled diagnostic.

    This is not a candidate and can never become the headline, because
    the ask was a solution that is simply Kumo. It answers a narrower
    question: how much signal does efficiency add once schedule
    adjustment is already solved by hand? If even this hybrid stays far
    from the target, the target was asking for signal the data does not
    carry, and no representation of the same table will find it.
    """

    def build(season: int, week: int) -> Ratings:
        built = table(data, DEEP, season, week)
        spreads = np.array(
            [
                graph.ratings(past, at)[home] - graph.ratings(past, at)[away]
                for past, at, home, away in built.origins
            ]
        )
        residual = Table(
            rows=built.rows,
            targets=built.targets - spreads,
            queries=built.queries,
            teams=built.teams,
            pairs=built.pairs,
            origins=built.origins,
        )
        current = graph.ratings(season, week)
        base = np.array([current[a] - current[b] for a, b in built.pairs])
        return ratings_from_margins(built, base + ridge_predict(residual, CEILING_LAM))

    return Method(data, build, DEEP.first_training + 1)


def run(data_dir: Path, cache_dir: Path, split: str) -> dict[str, object]:
    """Score one split with every method on identical cuts and games."""
    cuts = DEVELOPMENT if split == "development" else CONFIRMATION
    data = Data(data_dir).load()
    kumo = Kumo("small", cache_dir)
    graph = graph_method(data)
    methods = {
        "kumo": design_method(data, FROZEN, kumo.predict),
        "ridge_same_rows": design_method(data, FROZEN, _ridge(RIDGE_LAM)),
        "ridge_deep": design_method(data, DEEP, _ridge(RIDGE_LAM)),
        "graph": graph,
        "program_prior": graph_method(data, program=True),
        "ceiling_graph_plus_efficiency": ceiling_method(data, graph),
    }
    summaries = {}
    for name, method in methods.items():
        summaries[name] = summarize(method, cuts)
        pooled = summaries[name]["pooled"]
        sys.stdout.write(f"{split} {name}: {pooled}\n")
        sys.stdout.flush()
    ap_cuts: dict[str, dict[str, object]] = {}
    for season, week in cuts:
        poll = ap_poll(data_dir, season, week + 1)
        if not poll:
            sys.stdout.write(f"no AP poll for {season} week {week + 1}\n")
            continue
        ap_cuts[f"{season}-w{week}"] = ap_cut(
            graph.games(season, week),
            poll,
            {
                name: methods[name].ratings(season, week)
                for name in ("kumo", "graph", "ridge_deep")
            },
        )
    return {
        "split": split,
        "cuts": [f"{s}-w{w}" for s, w in cuts],
        "design": {
            "features_per_team": list(LEAN),
            "representation": FROZEN.representation,
            "max_rows": FROZEN.max_rows,
            "rounds": FROZEN.rounds,
            "cap": FROZEN.cap,
            "first_training": FROZEN.first_training,
            "regular_only": FROZEN.regular_only,
            "include_next": FROZEN.include_next,
            "kumo_size": "small",
        },
        "methods": summaries,
        "vs_graph": {
            name: compare(method, graph, cuts)
            for name, method in methods.items()
            if name != "graph"
        },
        "kumo_vs_program_prior": compare(
            methods["kumo"], methods["program_prior"], cuts
        ),
        "kumo_vs_ridge_same_rows": compare(
            methods["kumo"], methods["ridge_same_rows"], cuts
        ),
        "ap": {"cuts": ap_cuts, "pooled": pool_ap(ap_cuts)},
        "kumo_calls": kumo.calls,
        "kumo_seconds_uncached": kumo.seconds,
        "ratings": {
            name: {f"{s}-w{w}": methods[name].ratings(s, w) for s, w in cuts}
            for name in ("kumo", "graph")
        },
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: one split per invocation, development by default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".cache/kumo_efficiency")
    )
    parser.add_argument(
        "--split", choices=("development", "confirmation"), default="development"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or HERE / f"{args.split}.json"
    results = run(args.data_dir, args.cache_dir, args.split)
    out.write_text(json.dumps(results, indent=2) + "\n")
    sys.stdout.write(f"wrote {out}\n")


if __name__ == "__main__":
    main()
