"""Local Kumo Tabular as the one estimator, cached by the table's content.

The graph experiment cached Kumo answers by cut label, which quietly
serves stale predictions when a design changes under the same name. This
module hashes the actual rows, targets, queries, columns, size and task,
so a changed table is always a cache miss and an identical one never pays
twice.

SDM and torch are not project dependencies, so Kumo runs in its own
environment (``pip install structured-data-models pandas pyarrow`` with
CPU torch, Python 3.14) and the repo on the path, exactly as
``tabpfn_graph/kumo.py`` did. Weights come from ``nvidia/Kumo-Tabular``
on Hugging Face on first use. Nothing here calls an account or spends
anything; the cost is local CPU, and the module records it per cut.
"""

import hashlib
import importlib
import json
import sys
import time
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from research.kumo_efficiency.model import Design, Table

SEED = 0
CLASSES = 2
QUERY_BATCH = 256  # queries per predict call; context fits once


class Kumo:
    """One Kumo size and task, predicting whole tables, defaults untouched."""

    def __init__(self, size: str, cache_dir: Path, estimators: int = 1) -> None:
        """Remember the size; models load lazily, one per task.

        ``estimators`` is SDM's own column-shuffle ensembling inside one
        Kumo call, not a stack of models around it.
        """
        self.size = size
        self.estimators = estimators
        self.cache_dir = cache_dir
        self._models: dict[str, Any] = {}
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, dict[str, int]] = {}

    def _digest(self, design: Design, built: Table) -> str:
        digest = hashlib.sha256()
        digest.update(
            json.dumps(
                {
                    "size": self.size,
                    **({"estimators": self.estimators} if self.estimators != 1 else {}),
                    "target": design.target,
                    "columns": design.columns(),
                    "rows": list(built.rows.shape),
                    "queries": list(built.queries.shape),
                }
            ).encode()
        )
        for array in (built.rows, built.targets, built.queries):
            digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
        return digest.hexdigest()[:20]

    def _table(self, columns: list[str], values: np.ndarray) -> object:
        sdm = importlib.import_module("sdm")
        pandas = importlib.import_module("pandas")
        frame = pandas.DataFrame(dict(zip(columns, values.T, strict=True)))
        stypes = dict.fromkeys(columns, sdm.Stype.numerical)
        return sdm.TableTensor.from_pandas(frame, stypes=stypes, device="cpu")

    def predict(
        self, design: Design, season: int, week: int, built: Table
    ) -> np.ndarray:
        """Return predicted margins, or win probabilities for the win target.

        Regression takes the mean of Kumo's quantiles, which is the
        conditional mean a spread wants. Classification takes the
        probability of the winning class.
        """
        label = f"{design.name}-{season}-w{week}"
        self.calls[label] = {
            "training_rows": len(built.rows),
            "columns": int(built.rows.shape[1]),
            "queries": len(built.queries),
        }
        path = self.cache_dir / f"{self.size}-{self._digest(design, built)}.json"
        if path.exists():
            cached = np.array(json.loads(path.read_text()), dtype=float)
            if len(cached) == len(built.queries):
                return cached
        sdm = importlib.import_module("sdm")
        pandas = importlib.import_module("pandas")
        torch = importlib.import_module("torch")
        task = "classification" if design.target == "win" else "regression"
        if task not in self._models:
            self._models[task] = sdm.models.KumoTabular(
                task=task, size=self.size, device="cpu"
            )
        if task == "classification":
            target = sdm.TableTensor.from_pandas(
                pandas.DataFrame({"win": built.targets.astype(int)}),
                stypes={"win": sdm.Stype.categorical},
                device="cpu",
            )
        else:
            target = sdm.TableTensor.from_pandas(
                pandas.DataFrame({"margin": built.targets}),
                stypes={"margin": sdm.Stype.numerical},
                device="cpu",
            )
        columns = design.columns()
        started = time.time()
        model = self._models[task]
        model.fit(
            self._table(columns, built.rows),
            target,
            num_estimators=self.estimators,
            generator=torch.Generator().manual_seed(SEED),
        )
        chunks = []
        for first in range(0, len(built.queries), QUERY_BATCH):
            frame = model.predict(
                self._table(columns, built.queries[first : first + QUERY_BATCH])
            ).to_pandas()
            chunks.append(
                _win_probabilities(
                    [str(c) for c in frame.columns], frame.to_numpy(float)
                )
                if task == "classification"
                else np.asarray(frame.to_numpy(float).mean(1), dtype=float)
            )
        values = np.concatenate(chunks)
        self.seconds[label] = time.time() - started
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values.tolist()) + "\n")
        sys.stdout.write(
            f"kumo {self.size} {label}: {self.seconds[label]:.0f}s "
            f"rows={len(built.rows)} cols={built.rows.shape[1]} "
            f"queries={len(built.queries)}\n"
        )
        sys.stdout.flush()
        return values


def _win_probabilities(columns: list[str], numeric: np.ndarray) -> np.ndarray:
    """Return the class-1 column, however SDM names it, or fail loudly."""
    for candidate in ("1", "win_1", "prob_1", "class_1", "p1"):
        if candidate in columns:
            return np.asarray(numeric[:, columns.index(candidate)], dtype=float)
    if numeric.shape[1] == CLASSES:  # two classes, in label order
        return np.asarray(numeric[:, 1], dtype=float)
    msg = f"cannot find class-1 probabilities in Kumo output columns {columns}"
    raise ValueError(msg)
