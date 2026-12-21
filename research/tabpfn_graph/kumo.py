"""NVIDIA Kumo Tabular in the frozen pure design, development cuts only.

The question was whether an open tabular foundation model can stand in for
TabPFN while its monthly API limit is spent.
Kumo Tabular was the serious candidate, level with TabPFN-4 on TabArena and
open under OpenMDW-1.1, so this module gives it exactly the pure arm's
context and queries and changes nothing else.
The answer, in ``kumo.json``, is that it cannot resolve the graph: the large
model scores 0.620 where TabPFN scores 0.537, because its ratings come out
half as spread as the graph's.

This experiment has not scored the confirmation or test cuts here either.
Development is hard-coded, since a viability check has no business spending
virgin splits.

SDM and torch are not project dependencies, so this runs in its own
environment (``pip install structured-data-models pandas``, Python 3.12,
CPU torch is enough) with the repo on the path.
Weights come from ``nvidia/Kumo-Tabular`` on Hugging Face on first use, and
predicted margins cache in ``.cache/kumo/``, so a rerun needs no model at
all on a machine that has the cache.
"""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from research.evaluation import (
    metrics,
    predict,
)
from research.ranking_strategies.evaluate import scored_games
from research.ranking_strategies.model import Season, load_season
from research.tabpfn_graph.evaluate import DEVELOPMENT
from research.tabpfn_graph.model import (
    CUTS,
    FIRST_SEASON,
    Matrix,
    least_squares_ratings,
    pure_data,
)

HERE = Path(__file__).parent
COLUMNS = (
    "first",
    "second",
    "slot",
    "venue",
    "same",
    "week",
    "first_fcs",
    "second_fcs",
)
# The same three columns TabPFN was told are categorical. SDM keeps them and
# adds log counts above cardinality 50; it does not drop them.
CATEGORICAL = 3
SEED = 0


class Kumo:
    """Local Kumo Tabular regression, cached by cut, defaults untouched."""

    def __init__(self, size: str, cache_dir: Path) -> None:
        """Remember the size; the model itself loads on the first miss."""
        self.size = size
        self.cache_dir = cache_dir
        self._model: Any = None
        self.seconds: dict[str, float] = {}

    def _table(self, values: np.ndarray) -> object:
        sdm, pandas = importlib.import_module("sdm"), importlib.import_module("pandas")
        frame = pandas.DataFrame(dict(zip(COLUMNS, values.T, strict=True)))
        for name in COLUMNS[:CATEGORICAL]:
            frame[name] = frame[name].astype(int)
        stypes = {
            name: (
                sdm.Stype.categorical if index < CATEGORICAL else sdm.Stype.numerical
            )
            for index, name in enumerate(COLUMNS)
        }
        return sdm.TableTensor.from_pandas(frame, stypes=stypes, device="cpu")

    def predict(self, label: str, matrix: Matrix) -> np.ndarray:
        """Return predicted neutral margins, the mean of Kumo's quantiles.

        TabPFN's regressor returns a conditional mean, and the mean of the
        999 quantiles is the same quantity, so the comparison does not hinge
        on that choice. The median was checked once and moved nothing.
        """
        path = self.cache_dir / f"{self.size}-{label}.json"
        if path.exists():
            return np.array(json.loads(path.read_text()), dtype=float)
        sdm = importlib.import_module("sdm")
        pandas = importlib.import_module("pandas")
        torch = importlib.import_module("torch")
        if self._model is None:
            self._model = sdm.models.KumoTabular(
                task="regression", size=self.size, device="cpu"
            )
        target = sdm.TableTensor.from_pandas(
            pandas.DataFrame({"margin": matrix.targets}),
            stypes={"margin": sdm.Stype.numerical},
            device="cpu",
        )
        started = time.time()
        quantiles = self._model(
            x_context=self._table(matrix.rows),
            y_context=target,
            x_query=self._table(matrix.queries),
            generator=torch.Generator().manual_seed(SEED),
        )
        self.seconds[label] = time.time() - started
        values = np.asarray(quantiles.to_pandas().to_numpy(float).mean(1), dtype=float)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values.tolist()) + "\n")
        sys.stdout.write(f"{self.size} {label}: {self.seconds[label]:.0f}s\n")
        return values


def run(data_dir: Path, cache_dir: Path, sizes: tuple[str, ...]) -> dict[str, object]:
    """Score each Kumo size on the six development cuts, nothing later."""
    seasons: dict[int, Season] = {
        s: load_season(data_dir, s) for s in range(FIRST_SEASON, max(DEVELOPMENT) + 1)
    }
    cuts = tuple((s, w) for s in DEVELOPMENT for w in CUTS)
    arms: dict[str, object] = {}
    for size in sizes:
        kumo = Kumo(size, cache_dir)
        per_cut, pooled, spread = {}, [], {}
        for season, week in cuts:
            data = pure_data(seasons, season, week)
            margins = kumo.predict(f"{season}-w{week}", data.matrix)
            ratings = least_squares_ratings(data.teams, data.pairs, margins)
            items = predict(scored_games(seasons, season, week), ratings)
            per_cut[f"{season}-w{week}"] = metrics(items)
            spread[f"{season}-w{week}"] = float(np.std(list(ratings.values())))
            pooled.extend(items)
        arms[f"kumo_{size}"] = {
            "pooled": metrics(pooled),
            "cuts": per_cut,
            "rating_sd": spread,
            "inference_seconds": kumo.seconds,
        }
        sys.stdout.write(f"kumo_{size}: {metrics(pooled)}\n")
    return {
        "note": (
            "Kumo Tabular (NVIDIA, structured-data-models 0.4.0, weights "
            "nvidia/Kumo-Tabular v1.0.1, CPU) in the frozen pure design of "
            "this folder, library defaults throughout, on the six "
            "development cuts only. The graph scores 0.5352 and TabPFN "
            "0.5365 on the same games; see results.json. This experiment has "
            "not scored confirmation or the test."
        ),
        "seasons": list(DEVELOPMENT),
        "arms": arms,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: both sizes that were run, from cache when present."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/kumo"))
    parser.add_argument("--out", type=Path, default=HERE / "kumo.json")
    parser.add_argument("--sizes", default="large,small")
    args = parser.parse_args(argv)
    results = run(args.data_dir, args.cache_dir, tuple(args.sizes.split(",")))
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    sys.stdout.write(f"wrote {args.out}\n")


if __name__ == "__main__":
    main()
